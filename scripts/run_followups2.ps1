<#
.SYNOPSIS
Second round of follow-ups (R-077 to R-079): the question-27 reruns for the two-child loader fix, merge_reencode on 300 new questions and on Mistral, and two KIVI value fixes.

.DESCRIPTION
Same machinery as run_followups.ps1: skip a finished step, wait for a free GPU, check >= 15 GB free on C:, verify row counts, copy results and logs to
C:\Users\Student5\Projects\LAKV_backup\followups2_<stamp>\<step_name>\. Log: LAKV_backup\followups2_<stamp>.log
Rerunning the same command after an interruption resumes from the finished questions. The hour figures are guesses.
Steps 1-6 replay saved children (no new children). Run scripts/import_saved_children.py once before (done 2026-12-17; it is idempotent).
Step 1 is small and goes first: it reruns question 27 with the fixed loader and doubles as a smoke test of the replay.
Steps 7-8 (R-080) generate new Qwen3-8B children; the smoke gate (step 7) stops the queue before step 8 if merge_concat != real.

   1  fix2c_* (8 cells, question 27 only, every merge arm of the reported K >= 3 cells)   ~0.3 h
   2  reencode_k4_qwen25_q100_n300   (merge_reencode + merge_concat gate, questions 100-399)  ~2.0 h
   3  reencode_k3_mistral_n100       ~0.8 h
   4  reencode_k4_mistral_n100       ~0.9 h
   5  kivi_vfix_qwen3_8b_n300        (KIVI full = V per token; K 4-bit + V int8)  ~1.4 h
   6  kivi_vfix_qwen25_n300          ~1.2 h
   7  smoke gate: p2_fanin_k4_qwen3_8b_q100_n300, questions 100-109; merge_concat == real. Fail = exit 1   ~0.2 h
   8  p2_fanin_k4_qwen3_8b_q100_n300 (real, merge_concat, merge_right_aligned, merge_reencode, real@text; questions 100-399)  ~6.5 h
      (steps 7-8 finished 2026-12-17; step 7 now skips itself while step 8 verifies complete)
   9  R-081 gate: ctm_k2_qwen25_n300 (fanin_text_ids, K = 2); must reproduce audit_checks' rows on 0-99. Fail = exit 1   ~0.1 h
  10  ctm_k2_{qwen3_8b,mistral}_n300   ~0.2 h
  11  ctm_k3_{qwen25,qwen3_8b,mistral}_n100   ~0.2 h
  12  ctm_k4_{qwen25,qwen3_8b}_n400 (questions 0-399), ctm_k4_mistral_n100, fix2c_wavea_k4_qwen25_q{239,276}   ~0.7 h
Afterwards: python scripts/analyze_followups2.py   (R-081: --part 81)

-WaitForPid <id>: wait for that process to exit, then until no python process uses the GPU and under 3 GB VRAM is in use.
Give it the LAST queue already waiting for the GPU, or two queues will start at once.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File C:\Users\Student5\Projects\LAKV_wt\acl-main-upgrades\scripts\run_followups2.ps1 -DryRun
#>
param(
    [switch]$DryRun,
    [int]$StartAt = 1,
    [int]$StopAfter = 0,
    [int]$WaitForPid = 0
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# ---- settings ---------------------------------------------------------------------------------------------------
$Root        = Split-Path $PSScriptRoot -Parent        # the acl-main-upgrades worktree
$BackupRoot  = 'C:\Users\Student5\Projects\LAKV_backup'
$PythonExe   = 'C:\Users\Student5\Projects\LAKV\.venv\Scripts\python.exe'
$PollSeconds = 60
$MinFreeGB   = 15
$MaxIdleMiB  = 3000
# This PC has no paging file, so the commit limit equals RAM. On 2026-12-17 a Dell SupportAssist diagnostic briefly took
# 86 GB and every model load failed with "os error 1455". Wait for free commit before a job, and retry a job that dies
# on 1455 (run_matrix resumes per question, so a retry repeats nothing).
$MinFreeCommitGB  = 40
$MaxPagingRetries = 5
$RetryWaitSeconds = 300
$GpuScripts  = @('run_matrix.py', 'attention_mass.py', 'timing_control.py', 'search_optuna.py', 'sweep_grid.py', 'run.py',
                 'profile_slow_hop.py', 'fanin_attention.py', 'relay_scaling.py')
$Stamp       = (Get-Date).ToString('yyyyMMdd_HHmm')
$LogPath     = Join-Path $BackupRoot "followups2_$Stamp.log"
$QueueDir    = Join-Path $BackupRoot "followups2_$Stamp"
$script:LogReady = $false

$Qwen25  = 'Qwen/Qwen2.5-7B-Instruct'
$Mistral = 'mistralai/Mistral-7B-Instruct-v0.3'
$Qwen3   = 'Qwen/Qwen3-8B'

# A step = Name, Est (hours, text), Commands (each: Args for python, Label), Verify (python args; exit 0 = complete),
# Cells (matrix cell ids, for the dry-run check and the backup), Extra backup folders (relative to $Root).
function New-Step($Number, $Name, $Est, $Commands, $Verify, $Cells, $Extra, $GateVerify = @()) {
    # GateVerify non-empty = a fail-fast smoke gate: its verify commands run after the commands, any failure exits 1
    [pscustomobject]@{ Number = $Number; Name = $Name; Est = $Est; Commands = $Commands; Verify = $Verify; Cells = $Cells; Extra = $Extra
                       GateVerify = $GateVerify }
}
function New-Cmd($Label, $ArgList) { [pscustomobject]@{ Label = $Label; Args = $ArgList } }
function Cell-Cmd($Cell) { New-Cmd "run_matrix $Cell" @('scripts/run_matrix.py', '--cell', $Cell) }
function Cell-Step($Number, $Name, $Est, $Cells) {
    $cmds = @($Cells | ForEach-Object { Cell-Cmd $_ })
    # complete when EVERY cell verifies: verify args are tried one cell at a time by Test-StepDone
    New-Step $Number $Name $Est $cmds @($Cells | ForEach-Object { , @('scripts/verify_followups.py', 'cell', $_) }) $Cells @()
}

$FixCells = @('fix2c_k3_qwen25', 'fix2c_k4_qwen25', 'fix2c_k3_qwen3_8b', 'fix2c_k4_qwen3_8b', 'fix2c_k3_mistral', 'fix2c_k4_mistral',
               'fix2c_ctrl512_k4_qwen3_8b', 'fix2c_ctrl512_k4_mistral')
$Steps = @()
$Steps += Cell-Step 1 'step01_fix_two_child_q27'        '~0.3 h' $FixCells
$Steps += Cell-Step 2 'step02_reencode_k4_qwen25_q100'  '~2.0 h' @('reencode_k4_qwen25_q100_n300')
$Steps += Cell-Step 3 'step03_reencode_k3_mistral'      '~0.8 h' @('reencode_k3_mistral_n100')
$Steps += Cell-Step 4 'step04_reencode_k4_mistral'      '~0.9 h' @('reencode_k4_mistral_n100')
$Steps += Cell-Step 5 'step05_kivi_vfix_qwen3_8b'       '~1.4 h' @('kivi_vfix_qwen3_8b_n300')
$Steps += Cell-Step 6 'step06_kivi_vfix_qwen25'         '~1.2 h' @('kivi_vfix_qwen25_n300')
# R-080: new children, so a 10-question smoke gate first (merge_concat must equal real); if it fails the queue stops before step 8
$Q3Cell = 'p2_fanin_k4_qwen3_8b_q100_n300'
$Steps += New-Step 7 'step07_smoke_gate_q3_k4_q100' '~0.2 h' `
    @(New-Cmd "smoke $Q3Cell (questions 100-109)" @('scripts/run_matrix.py', '--cell', $Q3Cell, '--smoke', '--smoke_n', '10')) `
    @() @($Q3Cell) @("results\matrix_smoke\$Q3Cell") @(, @('scripts/verify_followups.py', 'smoke', '--n', '10', '--cell', $Q3Cell))
$Steps += Cell-Step 8 'step08_q3_k4_q100_n300'          '~6.5 h' @($Q3Cell)
# R-081: the content-matched text control (fanin_text_ids) at K = 2, 3, 4, replaying saved children. Step 9 is a gate: Qwen2.5
# K = 2 must reproduce audit_checks' fanin_text_ids rows token for token on questions 0-99, or the queue stops before 10-12.
$Steps += New-Step 9 'step09_ctm_gate_k2_qwen25' '~0.1 h' `
    @(Cell-Cmd 'ctm_k2_qwen25_n300') `
    @() @('ctm_k2_qwen25_n300') @() `
    @(@('scripts/verify_followups.py', 'cell', 'ctm_k2_qwen25_n300'), @('scripts/verify_followups.py', 'stream_gate'))
$Steps += Cell-Step 10 'step10_ctm_k2'                  '~0.2 h' @('ctm_k2_qwen3_8b_n300', 'ctm_k2_mistral_n300')
$Steps += Cell-Step 11 'step11_ctm_k3'                  '~0.2 h' @('ctm_k3_qwen25_n100', 'ctm_k3_qwen3_8b_n100', 'ctm_k3_mistral_n100')
$Steps += Cell-Step 12 'step12_ctm_k4'                  '~0.7 h' @('ctm_k4_qwen25_n400', 'ctm_k4_qwen3_8b_n400', 'ctm_k4_mistral_n100',
                                                                   'fix2c_wavea_k4_qwen25_q239', 'fix2c_wavea_k4_qwen25_q276')
# a smoke gate is not needed once the step it guards is complete (R-080 finished 2026-12-17)
$GateGuards = @{ 7 = 8 }

# ---- helpers ----------------------------------------------------------------------------------------------------
function Write-Log {
    param([string]$Message)
    $line = '{0}  {1}' -f (Get-Date).ToString('yyyy-MM-dd HH:mm:ss'), $Message
    Write-Host $line
    if ($script:LogReady) { Add-Content -Path $LogPath -Value $line -Encoding UTF8 }
}

function Get-OtherGpuJobs {
    $found = @()
    foreach ($proc in Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'") {
        $cmd = $proc.CommandLine
        if (-not $cmd) { continue }
        foreach ($script in $GpuScripts) {
            if ($cmd -match [regex]::Escape($script)) { $found += $proc; break }
        }
    }
    return $found
}

function Get-GpuUsedMiB {
    try {
        $out = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null
        if ($LASTEXITCODE -eq 0 -and $out) { return [int](($out | Select-Object -First 1).Trim()) }
    } catch { }
    return -1
}

function Get-GpuPythonApps {
    # python processes nvidia-smi lists as compute apps (on Windows/WDDM the list can be empty; the memory check backs it up)
    try {
        $out = & nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>$null
        if ($LASTEXITCODE -eq 0 -and $out) { return @($out | Where-Object { $_ -match 'python' }) }
    } catch { }
    return @()
}

function Wait-GpuFree {
    $first = $true
    while ($true) {
        $jobs = @(Get-OtherGpuJobs)
        $apps = @(Get-GpuPythonApps)
        $used = Get-GpuUsedMiB
        if ($jobs.Count -eq 0 -and $apps.Count -eq 0 -and ($used -lt 0 -or $used -lt $MaxIdleMiB)) { return }
        if ($first) {
            Write-Log ("  waiting for the GPU: {0} python job(s), {1} nvidia-smi python app(s), {2} MiB in use (checks every {3} s)" -f $jobs.Count, $apps.Count, $used, $PollSeconds)
            $first = $false
        }
        Start-Sleep -Seconds $PollSeconds
    }
}

function Get-FreeGB { [math]::Round((Get-PSDrive -Name C).Free / 1GB, 1) }

function Get-FreeCommitGB { [math]::Round((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB, 1) }

function Wait-CommitFree {
    $first = $true
    while ((Get-FreeCommitGB) -lt $MinFreeCommitGB) {
        if ($first) {
            Write-Log ("  waiting for memory: {0} GB commit free, need {1} GB (checks every {2} s)" -f (Get-FreeCommitGB), $MinFreeCommitGB, $PollSeconds)
            $first = $false
        }
        Start-Sleep -Seconds $PollSeconds
    }
}

function Get-LineCount([string]$Path) {
    if (-not (Test-Path $Path)) { return 0 }
    return @(Get-Content $Path).Count
}

function Invoke-PythonRetry([string[]]$ArgList, [string]$OutFile, [string]$Label) {
    # Invoke-Python, retried when the run died on the Windows paging-file error (os error 1455)
    $attempt = 0
    while ($true) {
        Wait-CommitFree
        $before = Get-LineCount $OutFile
        $code = Invoke-Python $ArgList $OutFile
        if ($code -eq 0 -or -not $OutFile) { return $code }
        $newText = (@(Get-Content $OutFile) | Select-Object -Skip $before) -join "`n"
        if ($newText -notmatch 'os error 1455|paging file is too small') { return $code }
        if ($attempt -ge $MaxPagingRetries) {
            Write-Log "  paging-file error again; giving up on $Label after $MaxPagingRetries retries"
            return $code
        }
        $attempt++
        Write-Log ("  paging-file error (os error 1455) in {0}; {1} GB commit free; retry {2} of {3} in {4} s" -f $Label, (Get-FreeCommitGB), $attempt, $MaxPagingRetries, $RetryWaitSeconds)
        Start-Sleep -Seconds $RetryWaitSeconds
    }
}

function Invoke-Python([string[]]$ArgList, [string]$OutFile) {
    # returns the exit code; console output goes to the screen and (if OutFile) to the file
    Push-Location $Root
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'   # Python warnings on stderr must not stop the queue; the exit code decides
    try {
        if ($OutFile) { & $PythonExe @ArgList 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $OutFile -Append | Out-Host }
        else          { & $PythonExe @ArgList 2>&1 | ForEach-Object { "$_" } | Out-Host }
        return [int]$LASTEXITCODE
    }
    finally { $ErrorActionPreference = $previous; Pop-Location }
}

function Invoke-PythonQuiet([string[]]$ArgList) {
    Push-Location $Root
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $text = & $PythonExe @ArgList 2>&1 | ForEach-Object { "$_" }
        return [pscustomobject]@{ Code = [int]$LASTEXITCODE; Text = @($text) }
    }
    finally { $ErrorActionPreference = $previous; Pop-Location }
}

function Test-StepDone($Step) {
    if ($Step.Verify.Count -eq 0) {
        # a smoke gate is "done" only when the step it guards is complete ($GateGuards)
        if ($GateGuards.ContainsKey($Step.Number)) {
            $guarded = @($Steps | Where-Object { $_.Number -eq $GateGuards[$Step.Number] })
            return ($guarded.Count -eq 1 -and (Test-StepDone $guarded[0]))
        }
        return $false
    }
    foreach ($verify in $Step.Verify) {
        if ((Invoke-PythonQuiet $verify).Code -ne 0) { return $false }
    }
    return $true
}

function Backup-Step($Step, [datetime]$Started) {
    $target = Join-Path $QueueDir $Step.Name
    New-Item -ItemType Directory -Force -Path $target | Out-Null
    $sources = @($Step.Extra)
    foreach ($cell in $Step.Cells) { $sources += "results\matrix\$cell" }
    foreach ($relative in $sources) {
        $source = Join-Path $Root $relative
        if (Test-Path $source) {
            $dest = Join-Path $target $relative
            New-Item -ItemType Directory -Force -Path (Split-Path $dest -Parent) | Out-Null
            Copy-Item -Path $source -Destination $dest -Recurse -Force
            Write-Log "  backup: copied $relative to $dest"
        } else { Write-Log "  backup: nothing at $source" }
    }
    # per-question logs written or extended during this step
    $logRoot = Join-Path $Root 'logs\run_condition'
    if (Test-Path $logRoot) {
        $count = 0
        foreach ($file in Get-ChildItem -Path $logRoot -Recurse -File | Where-Object { $_.LastWriteTime -ge $Started }) {
            $dest = Join-Path (Join-Path $target 'logs\run_condition') $file.FullName.Substring($logRoot.Length).TrimStart('\')
            New-Item -ItemType Directory -Force -Path (Split-Path $dest -Parent) | Out-Null
            Copy-Item -Path $file.FullName -Destination $dest -Force
            $count++
        }
        Write-Log "  backup: copied $count per-question log file(s) touched by this step"
    }
}

# ---- main -------------------------------------------------------------------------------------------------------
try {
    $todo = @($Steps | Where-Object { $_.Number -ge $StartAt -and ($StopAfter -le 0 -or $_.Number -le $StopAfter) })

    if ($DryRun) {
        Write-Log 'DRY RUN: nothing is waited for, run on a model or copied. No log file is written.'
        Write-Log "Worktree $Root"
        Write-Log "Log would be $LogPath ; backups $QueueDir"
        Write-Log ("Free space on C: {0} GB (minimum {1}); GPU memory in use {2} MiB; other GPU python jobs now: {3}" -f (Get-FreeGB), $MinFreeGB, (Get-GpuUsedMiB), @(Get-OtherGpuJobs).Count)
        if ($WaitForPid -gt 0) {
            $alive = [bool](Get-Process -Id $WaitForPid -ErrorAction SilentlyContinue)
            Write-Log "  -WaitForPid $WaitForPid : process is $(if ($alive) { 'running, the queue would wait for it' } else { 'NOT running, the queue would start at once' })"
        }
        $problems = 0
        foreach ($check in @($PythonExe, (Join-Path $Root 'scripts\run_matrix.py'), (Join-Path $Root 'scripts\verify_followups.py'))) {
            if (-not (Test-Path $check)) { Write-Log "  MISSING: $check"; $problems++ }
        }
        foreach ($step in $todo) {
            $status = if (Test-StepDone $step) { 'DONE (would skip)' } else { 'would run' }
            Write-Log ("{0,2}. {1,-44} {2}  est {3}" -f $step.Number, $step.Name, $status, $step.Est)
            foreach ($cmd in $step.Commands) { Write-Log ("      {0}: python {1}" -f $cmd.Label, ($cmd.Args -join ' ')) }
            foreach ($cell in $step.Cells) {
                $r = Invoke-PythonQuiet @('scripts/run_matrix.py', '--cell', $cell, '--dry_run')
                $bad = ($r.Code -ne 0) -or (@($r.Text | Where-Object { $_ -match 'NOT IMPLEMENTED:' }).Count -gt 0)
                $summary = ($r.Text | Where-Object { $_.Trim() } | Select-Object -Last 1)
                Write-Log ("      cell {0}: run_matrix --dry_run exit {1}; {2}" -f $cell, $r.Code, $summary)
                if ($bad) { $problems++; $r.Text | Select-Object -Last 6 | ForEach-Object { Write-Log "        $_" } }
            }
            foreach ($cmd in $step.Commands) {
                $scriptPath = Join-Path $Root ($cmd.Args[0].Replace('/', '\'))
                if (-not (Test-Path $scriptPath)) { Write-Log "  MISSING: $scriptPath"; $problems++ }
            }
        }
        Write-Log $(if ($problems -eq 0) { 'DRY RUN RESULT: every cell, script and flag checks out.' } else { "DRY RUN RESULT: $problems problem(s), see above." })
        exit $(if ($problems -eq 0) { 0 } else { 1 })
    }

    New-Item -ItemType Directory -Force -Path $QueueDir | Out-Null
    $script:LogReady = $true
    Write-Log "Follow-up round 2 started with $($todo.Count) step(s). Log: $LogPath ; backups: $QueueDir"
    $env:PYTHONUNBUFFERED = '1'
    $env:PYTHONIOENCODING = 'utf-8'

    if ($WaitForPid -gt 0) {
        Write-Log "Waiting for process $WaitForPid to exit ..."
        while (Get-Process -Id $WaitForPid -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 30 }
        Write-Log "Process $WaitForPid has exited. Checking that no other python process uses the GPU ..."
        Wait-GpuFree
        Write-Log '  GPU is free.'
    }

    $results = @(); $anyFailed = $false
    foreach ($step in $todo) {
        $label = "{0}. {1}" -f $step.Number, $step.Name
        $free = Get-FreeGB
        if ($free -lt $MinFreeGB) {
            Write-Log "STOP: only $free GB free on C: (need $MinFreeGB) before $label. Nothing further was run."
            $results += "$label : NOT RUN (disk)"
            Write-Log 'SUMMARY'; $results | ForEach-Object { Write-Log "  $_" }
            exit 1
        }
        if (Test-StepDone $step) {
            Write-Log "SKIP $label : already complete"
            $results += "$label : skipped (already complete)"
            continue
        }
        Wait-GpuFree
        $stepDir = Join-Path $QueueDir $step.Name
        New-Item -ItemType Directory -Force -Path $stepDir | Out-Null
        $outFile = Join-Path $stepDir 'console.log'
        Write-Log "START $label (est $($step.Est)); console output also in $outFile"
        $started = Get-Date
        $ok = $true; $codes = @()
        foreach ($cmd in $step.Commands) {
            Write-Log "  RUN $($cmd.Label)"
            $code = Invoke-PythonRetry $cmd.Args $outFile $cmd.Label
            $codes += $code
            if ($code -ne 0) { $ok = $false; Write-Log "  exit code $code for $($cmd.Label)"; if ($step.GateVerify.Count -gt 0) { break } }
        }
        if ($step.GateVerify.Count -gt 0) {
            if ($ok) {
                Write-Log '  smoke runs finished; verifying (row counts, merge_concat == real) ...'
                foreach ($gv in $step.GateVerify) {
                    $code = Invoke-Python $gv $outFile
                    if ($code -ne 0) { $ok = $false }
                }
            }
            Backup-Step $step $started
            if (-not $ok) {
                Write-Log "ABORT: the smoke gate failed (see $outFile). No later step was started."
                Write-Log 'SUMMARY'; Write-Log "  $label : FAILED"
                exit 1
            }
            Write-Log "END $label : OK, smoke gate passed"
            $results += "$label : OK"
            continue
        }
        # verify expected rows, back up
        foreach ($verify in $step.Verify) {
            $v = Invoke-PythonQuiet $verify
            $v.Text | ForEach-Object { Write-Log "    $_" }
            if ($v.Code -ne 0) { $ok = $false }
        }
        Backup-Step $step $started
        $minutes = [math]::Round(((Get-Date) - $started).TotalMinutes, 1)
        if ($ok) { Write-Log "END $label : OK after $minutes min"; $results += "$label : OK, $minutes min" }
        else { $anyFailed = $true; Write-Log "END $label : FAILED (exit codes $($codes -join ',')) after $minutes min"; $results += "$label : FAILED, $minutes min" }
    }

    $finalLogs = Join-Path $Root 'logs\run_condition'
    if (Test-Path $finalLogs) {
        $dest = Join-Path $QueueDir 'logs\run_condition'
        New-Item -ItemType Directory -Force -Path (Split-Path $dest -Parent) | Out-Null
        Copy-Item -Path $finalLogs -Destination $dest -Recurse -Force
        Write-Log "Final backup: copied $finalLogs"
    }
    Write-Log 'SUMMARY'
    foreach ($line in $results) { Write-Log "  $line" }
    Write-Log 'DONE'
    exit $(if ($anyFailed) { 2 } else { 0 })
}
catch {
    Write-Log ('ERROR: ' + $_.Exception.Message)
    Write-Log ('  at ' + $_.InvocationInfo.PositionMessage)
    exit 1
}
