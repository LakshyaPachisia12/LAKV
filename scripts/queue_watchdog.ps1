<#
.SYNOPSIS
Watchdog for queue 2 (run_queue2.ps1): waits for queue 1 to finish, runs queue 2, kills a hung step, and reruns the queue
until every step is done (at most MaxPasses passes).

.DESCRIPTION
1. Waits while run_queue.ps1 (queue 1) is still running, so the two queues never start jobs at the same time.
2. Pass loop (at most MaxPasses):
   - asks run_queue2.ps1 -DryRun how many steps are not done; stops when none are left;
   - starts run_queue2.ps1 (minimised window) and watches it every CheckSeconds;
   - a step counts as HUNG when its console log (LAKV_backup\queue2_*\stepNN_*.log) has not changed for StallMinutes AND
     the GPU was below 10% utilisation at the last 3 checks. Then the watchdog kills the step's Python process; the
     queue logs that step as FAILED and goes on with the next one. (Healthy steps print at least every ~25 questions or
     once per grid combination; the 3-hour default leaves a wide margin. A model download shows no GPU use but keeps
     writing nothing either, so the GPU rule alone is not used.)
   - when the queue exits, the next pass reruns it: finished steps are skipped, half-finished cells resume, and failed
     or killed steps get another try. A step that fails for a real reason fails at most MaxPasses times.
3. Writes everything to LAKV_backup\watchdog_<stamp>.log, with a final list of the steps still not done.

The watchdog never deletes results. Closing its window stops the watchdog (not the running queue).

.PARAMETER StallMinutes
Minutes without console output (plus an idle GPU) before a step is treated as hung. Default 180.

.PARAMETER MaxPasses
How many times to run the queue at most. Default 3.

.PARAMETER CheckSeconds
Seconds between checks. Default 300.

.PARAMETER DryRun
Prints what the watchdog would do now (is queue 1 running, how many steps are left) and exits.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File C:\Users\Student5\Projects\LAKV_wt\matrix-runner\scripts\queue_watchdog.ps1 -DryRun
powershell -ExecutionPolicy Bypass -File C:\Users\Student5\Projects\LAKV_wt\matrix-runner\scripts\queue_watchdog.ps1
#>
param(
    [int]$StallMinutes = 180,
    [int]$MaxPasses = 3,
    [int]$CheckSeconds = 300,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$Queue2      = 'C:\Users\Student5\Projects\LAKV_wt\matrix-runner\scripts\run_queue2.ps1'
$BackupRoot  = 'C:\Users\Student5\Projects\LAKV_backup'
$GpuScripts  = @('run_matrix.py', 'attention_mass.py', 'timing_control.py', 'sweep_grid.py', 'profile_slow_hop.py',
                 'fanin_attention.py', 'hf_cache_delete.py')
$IdleChecks  = 3          # consecutive low-GPU checks needed (with a silent log) before a kill
$IdlePercent = 10

$Stamp   = (Get-Date).ToString('yyyyMMdd_HHmm')
$LogPath = Join-Path $BackupRoot "watchdog_$Stamp.log"

function Write-Log([string]$Message) {
    $line = '{0}  {1}' -f (Get-Date).ToString('yyyy-MM-dd HH:mm:ss'), $Message
    Write-Host $line
    if (-not $DryRun) { Add-Content -Path $LogPath -Value $line -Encoding UTF8 }
}

function Get-ProcsMatching([string]$Pattern) {
    @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -and $_.CommandLine -match $Pattern })
}

function Test-Queue1Running {
    # run_queue.ps1 but not run_queue2.ps1
    @(Get-ProcsMatching 'run_queue\.ps1').Count -gt 0
}

function Get-RemainingSteps {
    $out = & powershell -ExecutionPolicy Bypass -File $Queue2 -DryRun 2>&1 | ForEach-Object { "$_" }
    return @($out | Where-Object { $_ -match '\bwould run\b' })
}

function Get-GpuUtil {
    try {
        $v = & nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>$null
        if ($LASTEXITCODE -eq 0 -and $v) { return [int](($v | Select-Object -First 1).Trim()) }
    } catch { }
    return -1
}

function Get-LatestStepLog {
    $dir = Get-ChildItem -Path $BackupRoot -Directory -Filter 'queue2_*' -ErrorAction SilentlyContinue |
           Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $dir) { return $null }
    return Get-ChildItem -Path $dir.FullName -Filter 'step*.log' -ErrorAction SilentlyContinue |
           Sort-Object LastWriteTime -Descending | Select-Object -First 1
}

function Get-StepProcs {
    $found = @()
    foreach ($s in $GpuScripts) { $found += Get-ProcsMatching ([regex]::Escape($s)) }
    return @($found | Where-Object { $_.Name -like 'python*' })
}

# ---- dry run ----------------------------------------------------------------------------------------------------
if ($DryRun) {
    Write-Log "DRY RUN. Queue 1 running now: $(Test-Queue1Running)"
    $left = @(Get-RemainingSteps)
    Write-Log "Queue 2 steps not done: $($left.Count)"
    $left | ForEach-Object { Write-Log "  $_" }
    Write-Log "Would wait for queue 1, then run queue 2 up to $MaxPasses time(s); hung = no output for $StallMinutes min and GPU < $IdlePercent% at $IdleChecks checks."
    exit 0
}

New-Item -ItemType Directory -Force -Path $BackupRoot | Out-Null
Write-Log "Watchdog started (stall $StallMinutes min, max $MaxPasses passes, check every $CheckSeconds s). Log: $LogPath"

# ---- 1. wait for queue 1 ----------------------------------------------------------------------------------------
if (Test-Queue1Running) {
    Write-Log 'Queue 1 (run_queue.ps1) is still running; waiting for it to finish.'
    while (Test-Queue1Running) { Start-Sleep -Seconds $CheckSeconds }
    Write-Log 'Queue 1 has finished.'
}

# ---- 2. passes --------------------------------------------------------------------------------------------------
for ($pass = 1; $pass -le $MaxPasses; $pass++) {
    $left = @(Get-RemainingSteps)
    if ($left.Count -eq 0) { Write-Log 'Every queue 2 step is done.'; break }
    Write-Log "PASS $pass of ${MaxPasses}: $($left.Count) step(s) not done. Starting run_queue2.ps1."
    $proc = Start-Process -FilePath 'powershell.exe' -ArgumentList @('-ExecutionPolicy', 'Bypass', '-File', $Queue2) `
                          -WindowStyle Minimized -PassThru
    $idle = 0
    while (-not $proc.HasExited) {
        Start-Sleep -Seconds $CheckSeconds
        if ($proc.HasExited) { break }
        $log = Get-LatestStepLog
        $steps = @(Get-StepProcs)
        if (-not $log -or $steps.Count -eq 0) { $idle = 0; continue }   # waiting for the GPU or between steps
        $silentMin = ((Get-Date) - $log.LastWriteTime).TotalMinutes
        $util = Get-GpuUtil
        if ($util -ge 0 -and $util -lt $IdlePercent) { $idle++ } else { $idle = 0 }
        if ($silentMin -ge $StallMinutes -and $idle -ge $IdleChecks) {
            Write-Log ("HUNG: {0} silent for {1:N0} min, GPU {2}% at {3} checks. Killing: {4}" -f $log.Name, $silentMin, $util, $idle,
                       (($steps | ForEach-Object { "$($_.ProcessId)" }) -join ', '))
            foreach ($p in $steps) { try { Stop-Process -Id $p.ProcessId -Force } catch { Write-Log "  could not kill $($p.ProcessId): $_" } }
            $idle = 0
        }
    }
    Write-Log "Queue 2 exited (pass $pass, exit code $($proc.ExitCode))."
}

# ---- 3. summary -------------------------------------------------------------------------------------------------
$left = @(Get-RemainingSteps)
if ($left.Count -eq 0) {
    Write-Log 'DONE: every queue 2 step is complete.'
} else {
    Write-Log "STOPPED after $MaxPasses pass(es) with $($left.Count) step(s) not done (see the queue2_* logs for why):"
    $left | ForEach-Object { Write-Log "  $_" }
}
