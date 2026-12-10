<#
.SYNOPSIS
ACL batch 3 (R-051 to R-054): 2Wiki fan-in and delegation, K=3/4 on Mistral, meankey. Unattended, runs after batch 2.

.DESCRIPTION
Same machinery as run_acl_queue.ps1 (which it was generated from): skip finished steps, wait for a free GPU, verify, back up.
  - Step 1 is a fail-fast smoke gate (10 questions of three cells, mechanical assertions only: row counts, no NaN / OOM /
    empty prediction in a finished session, exact splice counts, merge logs list K children, merge_concat == real at K=3).
    Any failure exits with code 1 and step 2 never starts.
  - A step that fails after step 1 is logged as FAILED and the queue goes on; the final exit code is then 2.
  - Free space on C: is checked before EVERY step (>= 15 GB, else exit code 1).
  - -WaitForPid: wait for that process to exit, then wait until no python process runs, nvidia-smi lists no python compute app
    and under 3 GB of VRAM is in use. (The wait before each step does the same check.)
This script runs from its own worktree (LAKV_wt\acl-batch3, branch exp/acl-batch3): the 2Wiki loaders it needs live only there,
so nothing in the tree that batch 2 is using was touched.

Steps (RTX 4090 hours are estimates from earlier cells):
   1  smoke gate: p2_fanin_merge_qwen25_2wiki_n300, p2_fanin_k3_mistral_n100, deleg2_c_qwen25_2wiki at 10 questions   (~0.3 h)
   2  p2_fanin_merge_qwen25_2wiki_n300     (R-051; real, merge_right_aligned, real@text, none; n=300)   ~2.5 h
   3  p2_fanin_merge_qwen3_8b_2wiki_n300   (R-051)                                                      ~2.7 h
   4  p2_fanin_k3_mistral_n100             (R-052; HotpotQA)                                            ~1.1 h
   5  p2_fanin_k4_mistral_n100             (R-052)                                                      ~1.4 h
   6  deleg2_c_qwen25_2wiki                (R-053; real, sinks_only, top10_ctx, prefix, text, none)     ~0.5 h
   7  meankey, Qwen2.5 and Mistral         (R-054; attention_mass --condition meankey, n=20)            ~0.6 h

Everything is copied (never moved or deleted) to C:\Users\Student5\Projects\LAKV_backup\acl_batch3_<stamp>\<step_name>\.
Log: C:\Users\Student5\Projects\LAKV_backup\acl_batch3_<stamp>.log

.PARAMETER DryRun
Prints the plan and checks every command (cells and loaders, scripts, flags). Runs no model, writes nothing.
.PARAMETER StartAt
Skip every step before this number (default 1). Use 2 to skip a gate that has already passed.
.PARAMETER StopAfter
Skip every step after this number (default 0 = to the end).
.PARAMETER WaitForPid
Process id to wait for (the batch-2 run_acl_queue.ps1 PowerShell process).

.EXAMPLE
powershell -ExecutionPolicy Bypass -File C:\Users\Student5\Projects\LAKV_wt\acl-batch3\scripts\run_acl_batch3.ps1 -DryRun
powershell -ExecutionPolicy Bypass -File C:\Users\Student5\Projects\LAKV_wt\acl-batch3\scripts\run_acl_batch3.ps1 -WaitForPid 18708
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
$GpuScripts  = @('run_matrix.py', 'attention_mass.py', 'timing_control.py', 'search_optuna.py', 'sweep_grid.py', 'run.py',
                 'profile_slow_hop.py', 'fanin_attention.py', 'relay_scaling.py')
$Stamp       = (Get-Date).ToString('yyyyMMdd_HHmm')
$LogPath     = Join-Path $BackupRoot "acl_batch3_$Stamp.log"
$QueueDir    = Join-Path $BackupRoot "acl_batch3_$Stamp"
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
    New-Step $Number $Name $Est $cmds @($Cells | ForEach-Object { , @('scripts/verify_acl_queue.py', 'cell', $_) }) $Cells @()
}

$smokeCells = @('p2_fanin_merge_qwen25_2wiki_n300', 'p2_fanin_k3_mistral_n100', 'deleg2_c_qwen25_2wiki')
$Steps = @()
$Steps += New-Step 1 'step01_smoke_gate' '~0.3 h' `
    @($smokeCells | ForEach-Object { New-Cmd "smoke $_ (10 questions)" @('scripts/run_matrix.py', '--cell', $_, '--smoke', '--smoke_n', '10') }) `
    @() $smokeCells @('results\matrix_smoke') @(, @('scripts/verify_acl_queue.py', 'smoke', '--set', 'c', '--n', '10'))
$Steps += Cell-Step 2 'step02_fanin_2wiki_qwen25_n300'   '~2.5 h' @('p2_fanin_merge_qwen25_2wiki_n300')
$Steps += Cell-Step 3 'step03_fanin_2wiki_qwen3_8b_n300' '~2.7 h' @('p2_fanin_merge_qwen3_8b_2wiki_n300')
$Steps += Cell-Step 4 'step04_fanin_k3_mistral_n100'     '~1.1 h' @('p2_fanin_k3_mistral_n100')
$Steps += Cell-Step 5 'step05_fanin_k4_mistral_n100'     '~1.4 h' @('p2_fanin_k4_mistral_n100')
$Steps += Cell-Step 6 'step06_deleg2_c_qwen25_2wiki'     '~0.5 h' @('deleg2_c_qwen25_2wiki')
$meanCmds = @(); $meanVerify = @()
foreach ($model in @($Qwen25, $Mistral)) {
    $short = $model.Split('/')[-1]
    $meanCmds += New-Cmd "attention_mass meankey $short (n=20)" @('scripts/attention_mass.py', '--model', $model, '--dataset', 'hotpotqa', '--condition', 'meankey', '--pct', '20', '--n', '20')
    $meanVerify += , @('scripts/verify_acl_queue.py', 'meankey', '--model', $short)
}
$Steps += New-Step 7 'step07_meankey' '~0.6 h' $meanCmds $meanVerify @() @('results\attention_mass')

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
        foreach ($check in @($PythonExe, (Join-Path $Root 'scripts\run_matrix.py'), (Join-Path $Root 'scripts\verify_acl_queue.py'))) {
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
    Write-Log "ACL queue started with $($todo.Count) step(s). Log: $LogPath ; backups: $QueueDir"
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
            $code = Invoke-Python $cmd.Args $outFile
            $codes += $code
            if ($code -ne 0) { $ok = $false; Write-Log "  exit code $code for $($cmd.Label)"; if ($step.GateVerify.Count -gt 0) { break } }
        }
        if ($step.GateVerify.Count -gt 0) {
            if ($ok) {
                Write-Log '  smoke runs finished; verifying (merge_concat == real, no NaN/OOM/truncation, exact splice counts, peak memory) ...'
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
        # steps 2-10: verify expected rows, back up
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
