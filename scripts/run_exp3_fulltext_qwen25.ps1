# Experiment 3 follow-up, local 4090 part (RESULTS_LOG R-106): the "full text" arm for Qwen2.5 at cap 0 and in the distractor arm.
#   0. Waits until run_exp3to6.ps1 has finished (no powershell process with that script, no run_matrix / attention_mass python running).
#      Does NOT edit or interrupt that queue. The queue's families 3, 5, 4, 6 take many hours, so this starts after all of them;
#      pass -NoWait to start sooner (only when the card is free).
#   1. A 10-question smoke of lb_qwen25_full_cap0_n200, checked by scripts\verify_exp3to6.py. Fail = nothing else is run.
#   2. The two full cells, each verified. run_matrix.py resumes from finished questions; a crash is retried up to 5 times after 5 minutes.
# Usage: powershell -ExecutionPolicy Bypass -File C:\Users\Student5\Projects\LAKV_wt\novelty-wave\scripts\run_exp3_fulltext_qwen25.ps1 [-DryRun] [-NoWait]
param([switch]$DryRun, [switch]$NoWait)

$Root = Split-Path -Parent $PSScriptRoot
$Py = 'C:\Users\Student5\Projects\LAKV\.venv\Scripts\python.exe'
$Stamp = Get-Date -Format 'yyyyMMdd_HHmm'
$Log = "C:\Users\Student5\Projects\LAKV_backup\exp3_fulltext_qwen25_$Stamp.log"
Set-Location $Root
$env:PYTHONIOENCODING = 'utf-8'

$Smoke = 'lb_qwen25_full_cap0_n200'
$Cells = 'lb_qwen25_full_cap0_n200', 'lb_qwen25_full_distract_n200'

function Write-Log($Message) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $Message"
    Write-Host $line
    if (-not $DryRun) { Add-Content -Path $Log -Value $line -Encoding utf8 }
}

function Invoke-Py([string[]]$ArgList, [int]$Retries = 0) {
    for ($attempt = 0; $attempt -le $Retries; $attempt++) {
        Write-Log "RUN python $($ArgList -join ' ')$(if ($attempt) { "  (retry $attempt)" })"
        & $Py @ArgList 2>&1 | Tee-Object -FilePath $Log -Append
        if ($LASTEXITCODE -eq 0) { return $true }
        Write-Log "exit code $LASTEXITCODE"
        if ($attempt -lt $Retries) { Start-Sleep -Seconds 300 }
    }
    return $false
}

function Test-QueueRunning {
    $queue = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match 'run_exp3to6\.ps1' }
    $python = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'run_matrix\.py|attention_mass\.py|verify_exp' }
    return [bool]($queue -or $python)
}

if ($DryRun) {
    foreach ($c in $Cells) { & $Py scripts/run_matrix.py --cell $c --dry_run | Select-Object -Last 1 }
    Write-Host "queue running right now: $(Test-QueueRunning)"
    exit 0
}

Write-Log "Exp 3 full-text (Qwen2.5) started. Log: $Log"
if (-not $NoWait) {
    while (Test-QueueRunning) {
        Write-Log 'run_exp3to6.ps1 (or a run_matrix / attention_mass python) is still running; waiting 5 minutes'
        Start-Sleep -Seconds 300
    }
}
Write-Log 'The card is free.'
if (-not (Invoke-Py @('scripts/run_matrix.py', '--cell', $Smoke, '--smoke', '--smoke_n', '10') 2) -or
    -not (Invoke-Py @('scripts/verify_exp3to6.py', $Smoke, '--smoke'))) {
    Write-Log 'smoke or its gates FAILED; nothing else run'
    exit 1
}
foreach ($c in $Cells) {
    if (-not (Invoke-Py @('scripts/run_matrix.py', '--cell', $c) 5)) { Write-Log "$c did not finish (rerun this script; it resumes)"; break }
    if (-not (Invoke-Py @('scripts/verify_exp3to6.py', $c))) { Write-Log "$c FAILED its gates; its results are not to be read"; break }
}
Write-Log 'DONE'
