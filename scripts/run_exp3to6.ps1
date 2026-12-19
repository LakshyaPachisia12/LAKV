# Experiments 3-6, local 4090 part (RESULTS_LOG R-096 to R-099). Order: 3 (latent bandwidth), 5 (band patching), 4 (role), 6a (depth).
#   0. Waits until Experiment 1 has finished (results\exp1_summary.json exists) and no run_matrix / attention_mass python is running.
#      If Experiment 1 aborted, that file never appears: rerun this script with -NoWait once the card is free.
#   1. For each family: a 10-question smoke of one representative cell, checked by scripts\verify_exp3to6.py. Fail = that family is skipped
#      and the script goes on to the next one (so one bad family does not block the rest). The full cells follow, each verified.
# run_matrix.py resumes from finished questions; a crash is retried up to 5 times after 5 minutes.
# Usage: powershell -ExecutionPolicy Bypass -File C:\Users\Student5\Projects\LAKV_wt\novelty-wave\scripts\run_exp3to6.ps1 [-DryRun] [-NoWait] [-Only 3,5,4,6]
param([switch]$DryRun, [switch]$NoWait, [string[]]$Only = @('3', '5', '4', '6'))

$Root = Split-Path -Parent $PSScriptRoot
$Py = 'C:\Users\Student5\Projects\LAKV\.venv\Scripts\python.exe'
$Stamp = Get-Date -Format 'yyyyMMdd_HHmm'
$Log = "C:\Users\Student5\Projects\LAKV_backup\exp3to6_$Stamp.log"
Set-Location $Root
$env:PYTHONIOENCODING = 'utf-8'

$Families = [ordered]@{
    '3' = @{ Smoke = 'lb_qwen25_cap0_n200'; Cells = 'lb_qwen25_cap0_n200', 'lb_qwen25_uncapped_n200', 'lb_qwen25_distract_n200', 'lb_qwen25_cap16_n200', 'lb_qwen25_cap64_n200', 'lb_qwen25_cap8_n200', 'lb_qwen25_cap32_n200' }
    '5' = @{ Smoke = 'bp_wrong_middle_qwen25_n100'; Cells = 'bp_ref_qwen25_n100', 'bp_ref_zero10_qwen25_n100', 'bp_wrong_bottom_qwen25_n100', 'bp_wrong_middle_qwen25_n100', 'bp_wrong_top_qwen25_n100', 'bp_zero10_bottom_qwen25_n100', 'bp_zero10_middle_qwen25_n100', 'bp_zero10_top_qwen25_n100' }
    '4' = @{ Smoke = 'rc_qwen25_caps_n200'; Cells = 'rc_qwen25_caps_n200', 'rc_qwen25_marker_n200', 'rc_mistral_caps_n200', 'rc_mistral_marker_n200' }
    '6' = @{ Smoke = 'sd_kivi_qwen25_musique_h4_n200'; Cells = 'sd_qwen25_musique_h2_n200', 'sd_kivi_qwen25_musique_h2_n200', 'sd_qwen25_musique_h4_n200', 'sd_kivi_qwen25_musique_h4_n200', 'sd_qwen25_musique_h3_n200', 'sd_kivi_qwen25_musique_h3_n200' }
}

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
    foreach ($f in $Only) {
        Write-Host "family $f (smoke $($Families[$f].Smoke)):"
        foreach ($c in $Families[$f].Cells) { & $Py scripts/run_matrix.py --cell $c --dry_run | Select-Object -Last 1 }
    }
    exit 0
}

Write-Log "Experiments 3-6 (4090) started. Families: $($Only -join ','). Log: $Log"
if (-not $NoWait) {
    while ((-not (Test-Path 'results\exp1_summary.json')) -or
           (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'run_matrix\.py|attention_mass\.py|verify_exp1' })) {
        Write-Log 'Experiment 1 / R-089 not finished (or a run is active); waiting 5 minutes'
        Start-Sleep -Seconds 300
    }
}
Write-Log 'The card is free.'
foreach ($f in $Only) {
    $fam = $Families[$f]
    if (-not (Invoke-Py @('scripts/run_matrix.py', '--cell', $fam.Smoke, '--smoke', '--smoke_n', '10') 2) -or
        -not (Invoke-Py @('scripts/verify_exp3to6.py', $fam.Smoke, '--smoke'))) {
        Write-Log "family $f : smoke or its gates FAILED; family skipped"
        continue
    }
    foreach ($c in $fam.Cells) {
        if (-not (Invoke-Py @('scripts/run_matrix.py', '--cell', $c) 5)) { Write-Log "$c did not finish (rerun this script; it resumes)"; break }
        if (-not (Invoke-Py @('scripts/verify_exp3to6.py', $c))) { Write-Log "$c FAILED its gates; its results are not to be read"; break }
    }
}
Write-Log 'DONE'
