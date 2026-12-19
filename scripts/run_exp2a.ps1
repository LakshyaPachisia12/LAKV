# Experiment 2 part A (RESULTS_LOG R-095): pre-softmax logit distribution and the attention mass on the zero-filled last 10% of the
# sender cache, Qwen2.5-7B, Mistral-7B and Qwen3-8B, HotpotQA questions 0-19 (local 4090, eager attention, a few minutes per run).
#   Per model: intact (with --logits) and zeroed, both at 10%. Then scripts/analyze_exp2a.py -> results/exp2a_summary.json.
# Waits for R-089 to exit unless -NoWait. A model whose two summaries already exist is skipped (safe to rerun).
# Usage: powershell -ExecutionPolicy Bypass -File C:\Users\Student5\Projects\LAKV_wt\novelty-wave\scripts\run_exp2a.ps1 [-DryRun] [-NoWait]
param([switch]$DryRun, [switch]$NoWait)

$Root = Split-Path -Parent $PSScriptRoot
$Py = 'C:\Users\Student5\Projects\LAKV\.venv\Scripts\python.exe'
$Models = 'Qwen/Qwen2.5-7B-Instruct', 'mistralai/Mistral-7B-Instruct-v0.3', 'Qwen/Qwen3-8B'
$Stamp = Get-Date -Format 'yyyyMMdd_HHmm'
$Log = "C:\Users\Student5\Projects\LAKV_backup\exp2a_$Stamp.log"
Set-Location $Root
$env:PYTHONIOENCODING = 'utf-8'

function Write-Log($Message) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $Message"
    Write-Host $line
    if (-not $DryRun) { Add-Content -Path $Log -Value $line -Encoding utf8 }
}

$Commands = @()
foreach ($m in $Models) {
    $stem = ($m -split '/')[-1]
    $Commands += , @($m, $stem, @('scripts/attention_mass.py', '--model', $m, '--dataset', 'hotpotqa', '--condition', 'intact', '--pct', '10', '--n', '20', '--logits'), "results\attention_mass\$($stem)_hotpotqa_intact10_logits.summary.json")
    $Commands += , @($m, $stem, @('scripts/attention_mass.py', '--model', $m, '--dataset', 'hotpotqa', '--condition', 'zeroed', '--pct', '10', '--n', '20'), "results\attention_mass\$($stem)_hotpotqa_zeroed10.summary.json")
}

if ($DryRun) {
    foreach ($c in $Commands) { Write-Host "python $($c[2] -join ' ')    -> $($c[3])" }
    Write-Host "python scripts/analyze_exp2a.py --json results/exp2a_summary.json"
    exit 0
}

Write-Log "Experiment 2A started. Log: $Log"
if (-not $NoWait) {
    while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'b1_gsm8k_mistral_n300' }) {
        Write-Log 'R-089 is still running; waiting 5 minutes'
        Start-Sleep -Seconds 300
    }
}
foreach ($c in $Commands) {
    if (Test-Path $c[3]) { Write-Log "skip (exists): $($c[3])"; continue }
    Write-Log "RUN python $($c[2] -join ' ')"
    & $Py @($c[2]) 2>&1 | Tee-Object -FilePath $Log -Append
    if ($LASTEXITCODE -ne 0) { Write-Log "ABORT: exit code $LASTEXITCODE"; exit 1 }
}
& $Py scripts/analyze_exp2a.py --json results/exp2a_summary.json 2>&1 | Tee-Object -FilePath $Log -Append
Write-Log 'DONE'
