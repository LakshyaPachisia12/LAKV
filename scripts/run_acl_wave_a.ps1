<#
.SYNOPSIS
Wave A (RESULTS_LOG.md R-064): prune each child's cache before the fan-in merge, K = 4 on HotpotQA.

.DESCRIPTION
Same machinery as run_acl_confirm.ps1: skip a finished step, wait for a free GPU, check >= 15 GB free on C:, verify,
copy results and logs to C:\Users\Student5\Projects\LAKV_backup\acl_wave_a_<stamp>\<step_name>\.
Log: LAKV_backup\acl_wave_a_<stamp>.log. Rerunning the same command after an interruption resumes.

   1  smoke gate: K=4, Qwen2.5, questions 400-409; the 100% arms must equal the full merges. Fail = exit 1   ~0.2 h
   2  stage 1: p in {10, 20, 30}, questions 400-499                                                          ~2.2 h
   3  apply the pre-registered selection rule (CPU), write results\wave_a\selected_p.json                     seconds
   4  stage 2 PRIMARY: Qwen2.5, questions 100-399, at the selected p                                         ~5.0 h
   5  stage 2 cross-model check: Qwen3-8B, same questions and p                                              ~6.5 h
   6  K = 3 at the same p, questions 100-199, both models (descriptive)                                      ~3.2 h
   7  attention entropy at K = 2, 3, 4, Qwen2.5, questions 100-149 (-SkipK3: K = 2 and 4 only)             ~0.5 h
   8  print the analysis (CPU)                                                                               seconds
Hours are estimates from the earlier K=3/4 cells. Steps 4 onward use the p from step 3; nobody chooses it by hand.
-StopAfter 4 gives the primary result only (about 7.5 h).
-SkipK3: step 7 runs K = 2 and K = 4 only. K = 3 needs the K = 3 cells of step 6 (real-arm logs, questions 100-149); without them
   the K = 3 command stops with a missing log. Use it when step 6 was not run.

-WaitForPid <id>: wait for that process to exit, then until no python process uses the GPU and under 3 GB VRAM is in use.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File C:\Users\Student5\Projects\LAKV_wt\acl-next\scripts\run_acl_wave_a.ps1 -DryRun
#>
param(
    [switch]$DryRun,
    [switch]$SkipK3,
    [int]$StartAt = 1,
    [int]$StopAfter = 0,
    [int]$WaitForPid = 0
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# ---- settings ---------------------------------------------------------------------------------------------------
$Root        = Split-Path $PSScriptRoot -Parent        # the acl-next worktree
$BackupRoot  = 'C:\Users\Student5\Projects\LAKV_backup'
$PythonExe   = 'C:\Users\Student5\Projects\LAKV\.venv\Scripts\python.exe'
$PollSeconds = 60
$MinFreeGB   = 15
$MaxIdleMiB  = 3000
$GpuScripts  = @('run_matrix.py', 'attention_mass.py', 'timing_control.py', 'search_optuna.py', 'sweep_grid.py', 'run.py',
                 'profile_slow_hop.py', 'fanin_attention.py', 'relay_scaling.py')
$Stamp       = (Get-Date).ToString('yyyyMMdd_HHmm')
$LogPath     = Join-Path $BackupRoot "acl_wave_a_$Stamp.log"
$QueueDir    = Join-Path $BackupRoot "acl_wave_a_$Stamp"
$script:LogReady = $false

$Qwen25  = 'Qwen/Qwen2.5-7B-Instruct'
$SelectedFile = Join-Path $Root 'results\wave_a\selected_p.json'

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
    New-Step $Number $Name $Est $cmds @($Cells | ForEach-Object { , @('scripts/verify_acl_queue.py', 'cell', $_) }) $Cells @()
}

$Steps = @()
$Steps += New-Step 1 'step01_smoke_gate' '~0.2 h' `
    @(New-Cmd 'smoke wavea_smoke_k4_qwen25 (questions 400-409)' @('scripts/run_matrix.py', '--cell', 'wavea_smoke_k4_qwen25', '--smoke', '--smoke_n', '10')) `
    @() @('wavea_smoke_k4_qwen25') @('results\matrix_smoke\wavea_smoke_k4_qwen25') @(, @('scripts/verify_acl_queue.py', 'smoke', '--set', 'e', '--n', '10'))
$Steps += Cell-Step 2 'step02_stage1_choose_p' '~2.2 h' @('wavea_dev_k4_qwen25')
$Steps += New-Step 3 'step03_select_p' 'seconds' `
    @(New-Cmd 'apply the selection rule' @('scripts/analyze_wave_a.py', 'select')) `
    @(, @('scripts/verify_acl_queue.py', 'selected')) @() @('results\wave_a')
$Steps += Cell-Step 4 'step04_confirm_qwen25_primary' '~5.0 h' @('wavea_confirm_p{P}_k4_qwen25')
$Steps += Cell-Step 5 'step05_confirm_qwen3_8b'       '~6.5 h' @('wavea_confirm_p{P}_k4_qwen3_8b')
$Steps += Cell-Step 6 'step06_k3_descriptive'         '~3.2 h' @('wavea_k3_p{P}_qwen25', 'wavea_k3_p{P}_qwen3_8b')

# K=2 children are the ones the finished n=300 cell logged (read only); K=3 and K=4 come from steps 6 and 4.
$K2Logs = Join-Path (Split-Path $Root -Parent) 'paper2-fanin\logs\run_condition'
$entropyCmds = @()
$entropyKs = if ($SkipK3) { @(2, 4) } else { @(2, 3, 4) }
foreach ($k in $entropyKs) {
    $argList = @('scripts/fanin_attention.py', '--model', $Qwen25, '--n', '50', '--first_qid', '100', '--n_children', "$k",
                 '--selected_p', 'results/wave_a/selected_p.json',
                 '--strategies', 'concat', 'right_aligned', 'pruned_concat', 'pruned_right_aligned')
    if ($k -eq 2) { $argList += @('--log_root', $K2Logs) }
    $entropyCmds += New-Cmd "attention entropy K=$k" $argList
}
$Steps += New-Step 7 'step07_attention_entropy' '~0.5 h' $entropyCmds @(, @(@('scripts/verify_acl_queue.py', 'entropy') + @(if ($SkipK3) { '--ks'; '2'; '4' }))) @() @('results\fanin_attention')
$Steps += New-Step 8 'step08_analysis' 'seconds' `
    @((New-Cmd 'analysis K=4' @('scripts/analyze_wave_a.py', 'confirm')), (New-Cmd 'analysis K=3' @('scripts/analyze_wave_a.py', 'k3'))) `
    @() @() @()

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
    if ($Step.Verify.Count -eq 0) { return $false }      # the smoke gate is never "done"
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

function Get-SelectedP {
    if (-not (Test-Path $SelectedFile)) { return $null }
    return [string](Get-Content -Path $SelectedFile -Raw | ConvertFrom-Json).p
}

function Test-NeedsP($Step) { return [bool](@($Step.Cells) -match '\{P\}') }

function Resolve-Step($Step, [string]$P) {
    # the same step with {P} filled in (cell ids, commands, verify commands)
    if (-not (Test-NeedsP $Step)) { return $Step }
    $cells = @($Step.Cells | ForEach-Object { $_.Replace('{P}', $P) })
    return Cell-Step $Step.Number $Step.Name $Step.Est $cells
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
        foreach ($check in @($PythonExe, (Join-Path $Root 'scripts\run_matrix.py'), (Join-Path $Root 'scripts\verify_acl_queue.py'),
                             (Join-Path $Root 'scripts\analyze_wave_a.py'), (Join-Path (Split-Path $Root -Parent) 'paper2-fanin\logs\run_condition'))) {
            if (-not (Test-Path $check)) { Write-Log "  MISSING: $check"; $problems++ }
        }
        $chosen = Get-SelectedP
        Write-Log $(if ($chosen) { "Selected p on file: $chosen" } else { 'No p selected yet: every cell of all three p values is checked.' })
        foreach ($step in $todo) {
            $variants = @(if (-not (Test-NeedsP $step)) { $step } elseif ($chosen) { Resolve-Step $step $chosen } else { '10', '20', '30' | ForEach-Object { Resolve-Step $step $_ } })
            $status = if ($variants.Count -eq 1 -and (Test-StepDone $variants[0])) { 'DONE (would skip)' } else { 'would run' }
            Write-Log ("{0,2}. {1,-44} {2}  est {3}" -f $step.Number, $step.Name, $status, $step.Est)
            foreach ($cmd in $step.Commands) { Write-Log ("      {0}: python {1}" -f $cmd.Label, ($cmd.Args -join ' ')) }
            foreach ($cell in @($variants | ForEach-Object { $_.Cells })) {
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
    Write-Log "Wave A started with $($todo.Count) step(s). Log: $LogPath ; backups: $QueueDir"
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
        if (Test-NeedsP $step) {
            $p = Get-SelectedP
            if (-not $p) {
                Write-Log "STOP: $label needs the selected p, and $SelectedFile does not exist (steps 2-3 did not finish)."
                Write-Log 'SUMMARY'; $results | ForEach-Object { Write-Log "  $_" }
                exit 1
            }
            $step = Resolve-Step $step $p
            Write-Log "  $label : p = $p, cells $($step.Cells -join ', ')"
        }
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
            $code = Invoke-Python $cmd.Args $outFile
            $codes += $code
            if ($code -ne 0) { $ok = $false; Write-Log "  exit code $code for $($cmd.Label)"; if ($step.GateVerify.Count -gt 0) { break } }
        }
        if ($step.GateVerify.Count -gt 0) {
            if ($ok) {
                Write-Log '  smoke runs finished; verifying (row counts, qid range, no NaN/OOM, exact splice counts) ...'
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
