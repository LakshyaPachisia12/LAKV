# Follow-ups to Experiments 4 and 5, local 4090 (RESULTS_LOG R-118, R-119, R-120). Order: cheapest first, so a stop leaves usable results.
#   M  R-118  Qwen2.5 role leak with the sender's system suffix hidden from attention (2 cells, cache arm only)
#   S  R-120B Qwen2.5 top third in three sub-bands (19-21, 22-24, 25-27) under zero10 (3 cells)
#   B  R-120A Mistral-7B zero-key bands (reference, whole-cache zero10, bottom / middle / top) (5 cells)
#   Q  R-119  Qwen3-8B role leak, caps then marker: a 10-question smoke, scripts\verify_exp3to6.py, then scripts\exp4_uptake_gate.py
#             (did the suffix take effect at the sender or the Verifier on at least 1 of 10 questions?). A cell that fails
#             any of the three is skipped and the queue goes on (Mistral's null in R-116 was uninformative for this reason).
# For M, S and B the smoke is one representative cell, checked by verify_exp3to6.py; failure skips that family. Every full cell is
# verified when it finishes. run_matrix.py resumes from finished questions; a crash is retried up to 5 times after 5 minutes.
# Waits while another run_matrix / attention_mass python is running on this machine (-NoWait skips that). Does not touch Modal.
# Usage: powershell -ExecutionPolicy Bypass -File C:\Users\Student5\Projects\LAKV_wt\novelty-wave\scripts\run_exp4_5_followup.ps1 [-DryRun] [-NoWait] [-Only M,S,B,Q]
param([switch]$DryRun, [switch]$NoWait, [string[]]$Only = @('M', 'S', 'B', 'Q'))

$Root = Split-Path -Parent $PSScriptRoot
$Py = 'C:\Users\Student5\Projects\LAKV\.venv\Scripts\python.exe'
$Stamp = Get-Date -Format 'yyyyMMdd_HHmm'
$LogDir = 'C:\Users\Student5\Projects\LAKV_backup'
$Log = "$LogDir\exp4_5_followup_$Stamp.log"
Set-Location $Root
$env:PYTHONIOENCODING = 'utf-8'

# Each step: a smoke cell (10 questions, verified), an optional uptake gate on that smoke, then the full cells in order.
$Steps = [ordered]@{
    'M'  = @{ Family = 'M'; Smoke = 'rc_qwen25_caps_masksys_n200'; Gate = $false; Cells = @('rc_qwen25_caps_masksys_n200', 'rc_qwen25_marker_masksys_n200') }
    'S'  = @{ Family = 'S'; Smoke = 'bp_zero10_top_b_qwen25_n100'; Gate = $false; Cells = @('bp_zero10_top_a_qwen25_n100', 'bp_zero10_top_b_qwen25_n100', 'bp_zero10_top_c_qwen25_n100') }
    'B'  = @{ Family = 'B'; Smoke = 'bp_zero10_top_mistral_n100'; Gate = $false; Cells = @('bp_ref_mistral_n100', 'bp_ref_zero10_mistral_n100', 'bp_zero10_bottom_mistral_n100', 'bp_zero10_middle_mistral_n100', 'bp_zero10_top_mistral_n100') }
    'Q1' = @{ Family = 'Q'; Smoke = 'rc_qwen3_caps_n200'; Gate = $true; Cells = @('rc_qwen3_caps_n200') }
    'Q2' = @{ Family = 'Q'; Smoke = 'rc_qwen3_marker_n200'; Gate = $true; Cells = @('rc_qwen3_marker_n200') }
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

$Selected = @($Steps.Keys | Where-Object { $Only -contains $Steps[$_].Family -or $Only -contains $_ })

if ($DryRun) {
    foreach ($k in $Selected) {
        $s = $Steps[$k]
        Write-Host "step $k (family $($s.Family); smoke $($s.Smoke)$(if ($s.Gate) { ' + uptake gate' })):"
        foreach ($c in $s.Cells) { & $Py scripts/run_matrix.py --cell $c --dry_run | Select-Object -Last 3 }
    }
    exit 0
}

if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir | Out-Null }
Write-Log "Experiment 4/5 follow-ups (4090) started. Steps: $($Selected -join ','). Log: $Log"
if (-not $NoWait) {
    while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'run_matrix\.py|attention_mass\.py|verify_exp1' }) {
        Write-Log 'another run is active on this machine; waiting 5 minutes'
        Start-Sleep -Seconds 300
    }
}
Write-Log 'The card is free.'
foreach ($k in $Selected) {
    $s = $Steps[$k]
    $smokeOk = (Invoke-Py @('scripts/run_matrix.py', '--cell', $s.Smoke, '--smoke', '--smoke_n', '10') 2) -and
               (Invoke-Py @('scripts/verify_exp3to6.py', $s.Smoke, '--smoke'))
    if ($smokeOk -and $s.Gate) {
        $smokeOk = Invoke-Py @('scripts/exp4_uptake_gate.py', $s.Smoke, '--n', '10', '--min', '1')
        if (-not $smokeOk) { Write-Log "step $k : the suffix did not take effect in the smoke; cell skipped (an uninformative null, not a result)" }
    }
    if (-not $smokeOk) {
        Write-Log "step $k : smoke or its gates FAILED; step skipped"
        continue
    }
    foreach ($c in $s.Cells) {
        if (-not (Invoke-Py @('scripts/run_matrix.py', '--cell', $c) 5)) { Write-Log "$c did not finish (rerun this script; it resumes)"; break }
        if (-not (Invoke-Py @('scripts/verify_exp3to6.py', $c))) { Write-Log "$c FAILED its gates; its results are not to be read"; break }
    }
}
Write-Log 'DONE'
