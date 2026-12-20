# Experiment 1 fp32 gate check on Modal (RESULTS_LOG R-107): 3-question smoke, then (only if it passes) the full run, detached.
# Stage the bundle on the volume first (see the top of scripts\modal_fp32_check.py). Nothing here spends money before the smoke passes.
# Usage (from LAKV_wt\novelty-wave):
#   powershell -ExecutionPolicy Bypass -File scripts\launch_modal_fp32_check.ps1 [-Models all] [-Ks 4]
param([string]$Models = 'all', [string]$Ks = '4')

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Modal = 'C:\Users\Student5\Projects\LAKV\.venv\Scripts\modal.exe'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location $Root

$staged = & $Modal volume ls lakv-vol exp1_fp32_src 2>&1 | Out-String
if ($staged -notmatch 'sets\.json') {
    Write-Host "The bundle is not on the volume (exp1_fp32_src/sets.json). Stage it first; see scripts\modal_fp32_check.py." -ForegroundColor Red
    exit 1
}
Write-Host "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  SMOKE (3 questions, Qwen2.5 K=4)"
& $Modal run scripts/modal_fp32_check.py --smoke
if ($LASTEXITCODE -ne 0) {
    Write-Host "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  SMOKE FAILED (exit $LASTEXITCODE). Full run NOT started." -ForegroundColor Red
    exit 1
}
Write-Host "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  SMOKE PASSED. Starting the full run detached: models=$Models ks=$Ks"
& $Modal run --detach scripts/modal_fp32_check.py --models $Models --ks $Ks
Write-Host "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  modal exited with $LASTEXITCODE (the detached app keeps running on Modal)."
