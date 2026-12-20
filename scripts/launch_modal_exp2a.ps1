# Experiment 2A on Modal (RESULTS_LOG R-110): 2-question smoke, then (only if it passes) the full n = 20 run, detached.
# One GPU type per call: -Models olmo2,llama31 (L40S) or -Models qwen25_14b (A100-80GB). Nothing here spends money before the smoke passes.
# Usage (from LAKV_wt\novelty-wave):
#   powershell -ExecutionPolicy Bypass -File scripts\launch_modal_exp2a.ps1 -Models olmo2,llama31
param([Parameter(Mandatory = $true)][string]$Models)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Modal = 'C:\Users\Student5\Projects\LAKV\.venv\Scripts\modal.exe'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location $Root

Write-Host "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  SMOKE (2 questions): $Models"
& $Modal run scripts/modal_exp2a.py --models $Models --smoke
if ($LASTEXITCODE -ne 0) {
    Write-Host "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  SMOKE FAILED (exit $LASTEXITCODE). Full run NOT started." -ForegroundColor Red
    exit 1
}
Write-Host "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  SMOKE PASSED. Starting the full run detached: $Models"
& $Modal run --detach scripts/modal_exp2a.py --models $Models
Write-Host "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  modal exited with $LASTEXITCODE (the detached app keeps running on Modal)."
