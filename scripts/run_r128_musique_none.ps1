# R-128: the MuSiQue no-cache arm for R-117's H = 2 cell, local 4090, one cell (200 questions, arm none). Does not touch Modal.
# A 10-question smoke checked by scripts\verify_exp3to6.py first; the full cell only if it passes; then the full cell is verified again.
# run_matrix.py resumes from finished questions; a crash is retried up to 5 times after 5 minutes. Waits while another run_matrix /
# attention_mass python is running on this machine (-NoWait skips that).
# Usage: powershell -ExecutionPolicy Bypass -File C:\Users\Student5\Projects\LAKV_wt\novelty-wave\scripts\run_r128_musique_none.ps1 [-DryRun] [-NoWait]
param([switch]$DryRun, [switch]$NoWait)

$Root = Split-Path -Parent $PSScriptRoot
$Py = 'C:\Users\Student5\Projects\LAKV\.venv\Scripts\python.exe'
$Cell = 'sd_none_qwen25_musique_h2_n200'
$LogDir = 'C:\Users\Student5\Projects\LAKV_backup'
$Log = "$LogDir\r128_musique_none_$(Get-Date -Format 'yyyyMMdd_HHmm').log"
Set-Location $Root
$env:PYTHONIOENCODING = 'utf-8'

if ($DryRun) { & $Py scripts/run_matrix.py --cell $Cell --dry_run; exit 0 }
if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir | Out-Null }

function Write-Log($Message) { $l = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $Message"; Write-Host $l; Add-Content -Path $Log -Value $l -Encoding utf8 }
function Invoke-Py([string[]]$ArgList, [int]$Retries = 0) {
    for ($i = 0; $i -le $Retries; $i++) {
        Write-Log "RUN python $($ArgList -join ' ')$(if ($i) { "  (retry $i)" })"
        & $Py @ArgList 2>&1 | Tee-Object -FilePath $Log -Append
        if ($LASTEXITCODE -eq 0) { return $true }
        Write-Log "exit code $LASTEXITCODE"
        if ($i -lt $Retries) { Start-Sleep -Seconds 300 }
    }
    return $false
}

if (-not $NoWait) {
    while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'run_matrix\.py|attention_mass\.py|verify_exp1' }) {
        Write-Log 'another run is active on this machine; waiting 5 minutes'
        Start-Sleep -Seconds 300
    }
}
Write-Log "R-128 started. Log: $Log"
if (-not ((Invoke-Py @('scripts/run_matrix.py', '--cell', $Cell, '--smoke', '--smoke_n', '10') 2) -and (Invoke-Py @('scripts/verify_exp3to6.py', $Cell, '--smoke')))) {
    Write-Log 'smoke or its gate FAILED; full cell NOT started'; exit 1
}
if (-not (Invoke-Py @('scripts/run_matrix.py', '--cell', $Cell) 5)) { Write-Log "$Cell did not finish (rerun this script; it resumes)"; exit 1 }
if (-not (Invoke-Py @('scripts/verify_exp3to6.py', $Cell))) { Write-Log "$Cell FAILED its gate; its results are not to be read"; exit 1 }
Write-Log 'DONE'
