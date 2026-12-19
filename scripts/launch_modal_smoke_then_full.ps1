# Run a 10-question Modal smoke of the given cells; only if it passes, start the full cells detached.
# Usage (from anywhere):
#   powershell -ExecutionPolicy Bypass -File <repo>\scripts\launch_modal_smoke_then_full.ps1 -Cells cellA,cellB
# All cells in one call must use the same GPU type (modal_runner groups by GPU and runs groups one after another),
# so launch one window per GPU type to run them in parallel.
param([Parameter(Mandatory = $true)][string[]]$Cells)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Modal = 'C:\Users\Student5\Projects\LAKV\.venv\Scripts\modal.exe'
$env:PYTHONIOENCODING = 'utf-8'
$list = ($Cells -join ',')
Set-Location $Root

Write-Host "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  SMOKE (10 questions): $list"
& $Modal run scripts/modal_runner.py --smoke --cells $list
if ($LASTEXITCODE -ne 0) {
    Write-Host "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  SMOKE FAILED (exit $LASTEXITCODE). Full run NOT started." -ForegroundColor Red
    exit 1
}
Write-Host "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  SMOKE PASSED. Starting the full run detached: $list"
& $Modal run --detach scripts/modal_runner.py --cells $list
Write-Host "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  modal exited with $LASTEXITCODE (the detached app keeps running on Modal)."
