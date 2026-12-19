# Experiment 1 (RESULTS_LOG R-094): decomposing the K >= 3 fan-in gap, Qwen2.5-7B and Qwen3-8B, questions 0-199 (local 4090).
#   0. Wait until the R-089 job (b1_gsm8k_mistral_n300) has exited: the card cannot hold two 7-8B models.
#   1. Import the saved children (idempotent), 10-question smoke on Qwen2.5 K=4, verify its gates. Fail = stop.
#   2. K = 3 children for questions 100-199 (x1_real_k3_*), then check that every cell has its children.
#   3. Replay cells, Qwen2.5 then Qwen3-8B, K = 2, 3, 4; each verified (gates) before the next starts.
#   4. The analysis (scripts/analyze_exp1.py) written to results/exp1_summary.json.
# run_matrix.py resumes from finished questions, so a crash (e.g. OSError 1455) is retried up to 5 times after a 5-minute wait.
# Usage: powershell -ExecutionPolicy Bypass -File C:\Users\Student5\Projects\LAKV_wt\novelty-wave\scripts\run_exp1.ps1 [-DryRun] [-NoWait]
param([switch]$DryRun, [switch]$NoWait)

$Root = Split-Path -Parent $PSScriptRoot
$Py = 'C:\Users\Student5\Projects\LAKV\.venv\Scripts\python.exe'
$Smoke = 'x1_smoke_qwen25_k4'
$Real = 'x1_real_k3_qwen25_q100', 'x1_real_k3_qwen3_8b_q100'
$Cells = 'x1_qwen25_k2_n200', 'x1_qwen25_k3_n200', 'x1_qwen25_k4_n200', 'x1_qwen3_8b_k2_n200', 'x1_qwen3_8b_k3_n200', 'x1_qwen3_8b_k4_n200'
$Stamp = Get-Date -Format 'yyyyMMdd_HHmm'
$Log = "C:\Users\Student5\Projects\LAKV_backup\exp1_$Stamp.log"
Set-Location $Root
$env:PYTHONIOENCODING = 'utf-8'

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

function Stop-Run($Message) { Write-Log "ABORT: $Message"; exit 1 }

if ($DryRun) {
    Write-Host "dry run: waits for R-089, imports children, then these cells (parameters only, no model):"
    foreach ($c in @($Smoke) + $Real + $Cells) { & $Py scripts/run_matrix.py --cell $c --dry_run | Select-Object -Last 3 }
    & $Py scripts/import_exp1_children.py --dry_run | Select-Object -Last 2
    exit $LASTEXITCODE
}

Write-Log "Experiment 1 started. Log: $Log"
if (-not $NoWait) {
    while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'b1_gsm8k_mistral_n300' }) {
        Write-Log 'R-089 is still running; waiting 5 minutes'
        Start-Sleep -Seconds 300
    }
}
Write-Log 'The card is free.'
if (-not (Invoke-Py @('scripts/import_exp1_children.py'))) { Stop-Run 'children import failed' }
if (-not (Invoke-Py @('scripts/run_matrix.py', '--cell', $Smoke, '--smoke', '--smoke_n', '10') 2)) { Stop-Run 'smoke run failed' }
if (-not (Invoke-Py @('scripts/verify_exp1.py', 'smoke'))) { Stop-Run 'smoke gates failed; nothing else was started' }
Write-Log 'Smoke gates passed.'
foreach ($c in $Real) {
    if (-not (Invoke-Py @('scripts/run_matrix.py', '--cell', $c) 5)) { Stop-Run "$c did not finish (rerun this script; it resumes)" }
}
if (-not (Invoke-Py @('scripts/verify_exp1.py', 'children'))) { Stop-Run 'a cell lacks its saved children' }
foreach ($c in $Cells) {
    if (-not (Invoke-Py @('scripts/run_matrix.py', '--cell', $c) 5)) { Stop-Run "$c did not finish (rerun this script; it resumes)" }
    if (-not (Invoke-Py @('scripts/verify_exp1.py', 'cell', $c))) { Stop-Run "$c failed its gates; later cells were NOT started" }
}
Invoke-Py @('scripts/analyze_exp1.py', '--json', 'results/exp1_summary.json') | Out-Null
Write-Log 'DONE'
