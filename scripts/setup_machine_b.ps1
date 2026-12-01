<#
.SYNOPSIS
  Set up machine B for the LAKV matrix: clone, checkout, venv, requirements, models, A1 gate, smoke run.
  Every step prints PASS, FAIL or SKIP. Read MACHINE_B_SETUP.md first.

.DESCRIPTION
  Nothing here tunes or runs a real cell. The A1 gate (50 questions per model) and the smoke run (5 questions per arm of
  one cell per model) use the GPU, so they are the slow steps. Use -DryRun to print every command without running it.

  Steps, in this order (the checkout comes before the requirements because requirements.txt differs per branch):
    1  free disk
    2  clone            3  checkout branch
    4  venv             5  requirements (torch from the cu128 index, then requirements.txt)
    6  CUDA visible     7  Hugging Face login
    8  download models  9  A1 gate per model
    10 smoke, one cell per model

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\setup_machine_b.ps1 -DryRun
  powershell -ExecutionPolicy Bypass -File scripts\setup_machine_b.ps1
#>
param(
    [string]$RepoUrl = "https://github.com/LakshyaPachisia12/LAKV.git",
    [string]$TargetDir = (Join-Path $HOME "Projects\LAKV"),
    [string]$Branch = "exp/matrix-runner",
    [int]$MinFreeGB = 80,
    [int]$A1Questions = 50,
    [switch]$SkipA1,
    [switch]$SkipSmoke,
    [switch]$DryRun
)

# Native programs write progress to stderr. Under 'Stop' that would be treated as an error, so check exit codes instead.
$ErrorActionPreference = "Continue"

$Models = @(
    @{ Name = "mistralai/Mistral-7B-Instruct-v0.3"; Short = "Mistral-7B-Instruct-v0.3"; SmokeCell = "chain_mistral_hotpot" },
    @{ Name = "Qwen/Qwen3-4B"; Short = "Qwen3-4B"; SmokeCell = "chain_qwen3_4b_hotpot" },
    @{ Name = "Qwen/Qwen3-8B"; Short = "Qwen3-8B"; SmokeCell = "chain_qwen3_8b_hotpot" }
)
$CudaIndex = "https://download.pytorch.org/whl/cu128"
$TorchVersion = "2.11.0"

$script:Results = New-Object System.Collections.ArrayList
$script:SetupOk = $true
$script:Python = "python"

function Add-Result {
    param([string]$Step, [string]$Status, [string]$Detail)
    $line = "[{0}] {1}" -f $Status, $Step
    if ($Detail) { $line = "$line - $Detail" }
    Write-Host $line
    [void]$script:Results.Add([pscustomobject]@{ Step = $Step; Status = $Status; Detail = $Detail })
}

# Run one native command. Returns $true when its exit code is 0. In a dry run it only prints the command.
function Invoke-Native {
    param([string]$Exe, [string[]]$Arguments)
    Write-Host ("    > {0} {1}" -f $Exe, ($Arguments -join " "))
    if ($DryRun) { return $true }
    # Out-Host keeps the program's output off the pipeline, so only the $true or $false below is returned.
    & $Exe @Arguments | Out-Host
    return ($LASTEXITCODE -eq 0)
}

# Run one step: a script block that returns $true or $false. Prints PASS or FAIL.
function Invoke-Step {
    param([string]$Name, [scriptblock]$Action, [bool]$Setup = $false)
    Write-Host ""
    Write-Host "== $Name"
    $ok = $false
    try {
        $ok = [bool](& $Action)
    } catch {
        Write-Host ("    error: {0}" -f $_.Exception.Message)
        $ok = $false
    }
    if ($ok) {
        $status = "PASS"
        if ($DryRun) { $status = "PASS (dry run)" }
        Add-Result $Name $status ""
    } else {
        Add-Result $Name "FAIL" ""
        if ($Setup) { $script:SetupOk = $false }
    }
    return $ok
}

function Skip-Step {
    param([string]$Name, [string]$Why)
    Write-Host ""
    Write-Host "== $Name"
    Add-Result $Name "SKIP" $Why
}

function Invoke-Check {
    param([string[]]$CheckArguments)
    $all = @("scripts\machine_b_checks.py") + $CheckArguments
    return (Invoke-Native $script:Python $all)
}

# ── setup steps ─────────────────────────────────────────────────────────────────────────────────────────────────────

function Step-FreeDisk {
    # The venv does not exist yet, so this is plain PowerShell. The check is on the drive that will hold the clone,
    # which is also where the Hugging Face cache goes unless HF_HOME says otherwise.
    $letter = (Split-Path $TargetDir -Qualifier).TrimEnd(":")
    $freeGB = [math]::Round((Get-PSDrive -Name $letter).Free / 1GB, 0)
    Write-Host ("    {0} GB free on drive {1}:, need {2} GB (3 models about 40 GB, venv about 8 GB, datasets, logs and donor pools)" -f $freeGB, $letter, $MinFreeGB)
    return ($freeGB -ge $MinFreeGB)
}

function Step-Clone {
    if (Test-Path (Join-Path $TargetDir ".git")) {
        Write-Host "    already cloned: $TargetDir"
        return (Invoke-Native "git" @("-C", $TargetDir, "fetch", "origin"))
    }
    $parent = Split-Path $TargetDir -Parent
    if (-not $DryRun) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
    return (Invoke-Native "git" @("clone", $RepoUrl, $TargetDir))
}

function Step-Checkout {
    if (-not $DryRun) { Set-Location $TargetDir }
    $ok = Invoke-Native "git" @("checkout", $Branch)
    if (-not $ok) { return $false }
    return (Invoke-Native "git" @("pull", "--ff-only", "origin", $Branch))
}

function Step-Venv {
    $venvPython = Join-Path $TargetDir ".venv\Scripts\python.exe"
    if (-not (Test-Path $venvPython)) {
        if (-not (Invoke-Native "python" @("-m", "venv", ".venv"))) { return $false }
    } else {
        Write-Host "    .venv already exists"
    }
    $script:Python = $venvPython
    return (Invoke-Native $script:Python @("--version"))
}

function Step-Requirements {
    $torch = "torch==$TorchVersion"
    if (-not (Invoke-Native $script:Python @("-m", "pip", "install", $torch, "--index-url", $CudaIndex))) { return $false }
    return (Invoke-Native $script:Python @("-m", "pip", "install", "-r", "requirements.txt"))
}

# ── model steps ─────────────────────────────────────────────────────────────────────────────────────────────────────

function Step-Download {
    param($Model)
    return (Invoke-Check @("download", "--model", $Model.Name))
}

function Step-A1 {
    param($Model)
    $outDir = "logs\a1_machine_b\$($Model.Short)"
    $ok = Invoke-Native $script:Python @("scripts\a1_cache_equals_text_v2.py", "--model", $Model.Name, "--dtype", "bfloat16",
                                          "--n", "$A1Questions", "--output_dir", $outDir)
    if (-not $ok) { return $false }
    return (Invoke-Check @("a1_verdict", "--dir", $outDir))
}

function Step-Smoke {
    param($Model)
    $ok = Invoke-Native $script:Python @("scripts\run_matrix.py", "--machine", "B", "--smoke", "--cell", $Model.SmokeCell)
    if (-not $ok) { return $false }
    return (Invoke-Check @("smoke_rows", "--cell", $Model.SmokeCell))
}

# ── run ─────────────────────────────────────────────────────────────────────────────────────────────────────────────

Write-Host "Machine B setup. Branch $Branch into $TargetDir. DryRun: $DryRun"

[void](Invoke-Step "1 free disk" { Step-FreeDisk } $true)

if ($script:SetupOk) { [void](Invoke-Step "2 clone" { Step-Clone } $true) } else { Skip-Step "2 clone" "disk check failed" }
if ($script:SetupOk) { [void](Invoke-Step "3 checkout $Branch" { Step-Checkout } $true) } else { Skip-Step "3 checkout $Branch" "an earlier setup step failed" }
if ($script:SetupOk) { [void](Invoke-Step "4 venv" { Step-Venv } $true) } else { Skip-Step "4 venv" "an earlier setup step failed" }
if ($script:SetupOk) { [void](Invoke-Step "5 requirements" { Step-Requirements } $true) } else { Skip-Step "5 requirements" "an earlier setup step failed" }
if ($script:SetupOk) { [void](Invoke-Step "6 CUDA visible to torch" { Invoke-Check @("cuda") } $true) } else { Skip-Step "6 CUDA visible to torch" "an earlier setup step failed" }

Write-Host ""
Write-Host "REMINDER: Mistral-7B-Instruct-v0.3 is a gated model. Log in (hf auth login) and accept its licence on its Hugging Face page."
if ($script:SetupOk) { [void](Invoke-Step "7 Hugging Face login" { Invoke-Check @("hf_login") } $true) } else { Skip-Step "7 Hugging Face login" "an earlier setup step failed" }

$Downloaded = @{}
foreach ($model in $Models) {
    $name = "8 download $($model.Name)"
    if ($script:SetupOk) {
        $Downloaded[$model.Name] = Invoke-Step $name { Step-Download $model }
    } else {
        $Downloaded[$model.Name] = $false
        Skip-Step $name "setup failed"
    }
}

$A1Passed = @{}
foreach ($model in $Models) {
    $name = "9 A1 gate $($model.Short)"
    $A1Passed[$model.Name] = $false
    if ($SkipA1) { Skip-Step $name "-SkipA1"; continue }
    if (-not $Downloaded[$model.Name]) { Skip-Step $name "the model is not downloaded"; continue }
    $A1Passed[$model.Name] = Invoke-Step $name { Step-A1 $model }
}

foreach ($model in $Models) {
    $name = "10 smoke $($model.SmokeCell)"
    if ($SkipSmoke) { Skip-Step $name "-SkipSmoke"; continue }
    if (-not $Downloaded[$model.Name]) { Skip-Step $name "the model is not downloaded"; continue }
    if (-not $SkipA1 -and -not $A1Passed[$model.Name]) { Write-Host "    note: A1 did not pass for this model, so its cells would not count yet" }
    [void](Invoke-Step $name { Step-Smoke $model })
}

Write-Host ""
Write-Host "==== summary ===="
$script:Results | ForEach-Object { Write-Host ("{0,-16} {1} {2}" -f $_.Status, $_.Step, $_.Detail) }
$failed = @($script:Results | Where-Object { $_.Status -eq "FAIL" })
if ($failed.Count -gt 0) {
    Write-Host ("{0} step(s) FAILED. Fix them before running any cell on machine B." -f $failed.Count)
    exit 1
}
Write-Host "No step failed. Next: write the GPU name into configs/matrix.yaml, then python scripts\run_matrix.py --machine B --print_tuning."
exit 0
