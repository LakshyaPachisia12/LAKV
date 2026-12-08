<#
.SYNOPSIS
Waits for the running queue 2 step to finish, then stops the old watchdog and queue 2 and starts a fresh watchdog, so the
new step list (run_queue2.ps1, edited 7 Dec: X1-X4) is picked up. Run it in a NEW terminal and leave it open: it turns
into the new watchdog.

.DESCRIPTION
1. Finds the newest LAKV_backup\queue2_* folder and waits (checking every 60 s) until its queue.log has a line that ends
   step -WaitStep (default: "END 15. musique_check_qwen25").
2. Stops: every other process running queue_watchdog.ps1 or run_queue2.ps1, and every python process running one of the
   queue's GPU scripts (so a step the old queue may have just started is stopped too; finished results are kept, cells
   and grids resume).
3. Waits 15 s for the GPU to free, then runs queue_watchdog.ps1 in this terminal.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File C:\Users\Student5\Projects\LAKV_wt\matrix-runner\scripts\handover_queue.ps1
powershell -ExecutionPolicy Bypass -File C:\Users\Student5\Projects\LAKV_wt\matrix-runner\scripts\handover_queue.ps1 -DryRun
#>
param(
    [string]$WaitStep = 'END 15. musique_check_qwen25',
    [int]$CheckSeconds = 60,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$BackupRoot = 'C:\Users\Student5\Projects\LAKV_backup'
$Watchdog   = 'C:\Users\Student5\Projects\LAKV_wt\matrix-runner\scripts\queue_watchdog.ps1'
$GpuScripts = @('run_matrix.py', 'attention_mass.py', 'timing_control.py', 'sweep_grid.py', 'profile_slow_hop.py',
                'fanin_attention.py', 'hf_cache_delete.py')

function Say([string]$Message) { Write-Host ('{0}  {1}' -f (Get-Date).ToString('yyyy-MM-dd HH:mm:ss'), $Message) }

function Get-QueueLog {
    $dir = Get-ChildItem -Path $BackupRoot -Directory -Filter 'queue2_*' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $dir) { throw "no queue2_* folder in $BackupRoot" }
    return Join-Path $dir.FullName 'queue.log'
}

function Test-StepEnded([string]$Log) {
    if (-not (Test-Path $Log)) { return $false }
    return @(Select-String -Path $Log -SimpleMatch $WaitStep).Count -gt 0
}

function Get-OldQueueProcs {
    $all = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -and $_.ProcessId -ne $PID })
    $queue = @($all | Where-Object { $_.CommandLine -match 'queue_watchdog\.ps1|run_queue2\.ps1' -and
                                      $_.CommandLine -notmatch 'handover_queue\.ps1' })
    $pattern = ($GpuScripts | ForEach-Object { [regex]::Escape($_) }) -join '|'
    $python = @($all | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -match $pattern })
    return @($queue + $python)
}

$log = Get-QueueLog
Say "Watching $log for: $WaitStep"
if ($DryRun) {
    Say "DRY RUN. Step ended already: $(Test-StepEnded $log)"
    Get-OldQueueProcs | ForEach-Object { Say ("  would stop {0}: {1}" -f $_.ProcessId, $_.CommandLine.Substring(0, [Math]::Min(120, $_.CommandLine.Length))) }
    Say "Then would start: $Watchdog"
    exit 0
}

while (-not (Test-StepEnded $log)) { Start-Sleep -Seconds $CheckSeconds }
Say 'The step has ended. Stopping the old watchdog, queue 2 and any step it started.'
foreach ($p in Get-OldQueueProcs) {
    try { Stop-Process -Id $p.ProcessId -Force; Say "  stopped $($p.ProcessId)" } catch { Say "  could not stop $($p.ProcessId): $_" }
}
Start-Sleep -Seconds 15
Say 'Starting the new watchdog (it runs queue 2 with the new step list; finished steps are skipped).'
& powershell -ExecutionPolicy Bypass -File $Watchdog
