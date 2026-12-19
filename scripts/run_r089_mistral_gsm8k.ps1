# R-089: Mistral-7B content-matched chain on GSM8K (local 4090).
#   1. 10-question smoke (questions 400-409, real + real@text) and its checks (verify_wave_c.py smoke1). Fail = stop.
#   2. The full cell b1_gsm8k_mistral_n300 (real, real@text, wrong, wrong@text), then verify_wave_c.py cell.
# run_matrix.py resumes from finished questions, so a crash (e.g. OSError 1455, no paging file) is retried up to
# 5 times after a 5-minute wait. Usage:
#   powershell -ExecutionPolicy Bypass -File C:\Users\Student5\Projects\LAKV_wt\acl-wave-c\scripts\run_r089_mistral_gsm8k.ps1 [-DryRun]
param([switch]$DryRun)

$Root = Split-Path -Parent $PSScriptRoot
$Py = 'C:\Users\Student5\Projects\LAKV\.venv\Scripts\python.exe'
$Smoke = 'wavec_smoke_b1_gsm8k_mistral'
$Cell = 'b1_gsm8k_mistral_n300'
$Stamp = Get-Date -Format 'yyyyMMdd_HHmm'
$Log = "C:\Users\Student5\Projects\LAKV_backup\r089_mistral_gsm8k_$Stamp.log"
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

if ($DryRun) {
    foreach ($c in $Smoke, $Cell) { & $Py scripts/run_matrix.py --cell $c --dry_run }
    exit $LASTEXITCODE
}

Write-Log "R-089 started. Log: $Log"
if (-not (Invoke-Py @('scripts/run_matrix.py', '--cell', $Smoke, '--smoke', '--smoke_n', '10') 2)) { Write-Log 'ABORT: smoke run failed'; exit 1 }
if (-not (Invoke-Py @('scripts/verify_wave_c.py', 'smoke1', $Smoke))) { Write-Log 'ABORT: smoke checks failed; the full cell was NOT started'; exit 1 }
Write-Log 'Smoke gate passed. Starting the full cell.'
if (-not (Invoke-Py @('scripts/run_matrix.py', '--cell', $Cell) 5)) { Write-Log 'FAILED: full cell did not finish (rerun this script; it resumes)'; exit 1 }
if (-not (Invoke-Py @('scripts/verify_wave_c.py', 'cell', $Cell))) { Write-Log 'FAILED: cell checks'; exit 1 }
Write-Log 'DONE'
