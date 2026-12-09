<#
.SYNOPSIS
Queue 2: the GPU runs of docs/plans/EXPERIMENT_LIST_DEC7.md (P0 first, then P1), one after another.

.DESCRIPTION
Same machinery as run_queue.ps1 (skip done steps, wait for a free GPU, verify, back up, continue on failure). The IDs in
brackets are the experiment-list IDs. About 85 GPU-hours in total.
   UPDATED 7 Dec (evening): Llama removed (gated); the thesis experiments X1-X4 (docs/plans/THESIS_DECISION_DEC7.md)
   inserted right after the MuSiQue check, ahead of the dose grids. The numbers below are the original ones; run with
   -DryRun for the current list.
   1-3   attention_mass intact, Qwen2.5 / Mistral / Qwen3-8B         [M1]  baseline for R-017
   4-13  attention_mass zeroed + intact on Qwen3-4B, Qwen3-1.7B, OLMo-2-7B (QK-norm) and Qwen2.5-3B,
         Llama-3.1-8B (no QK-norm)                                    [M2]  QK-norm test (downloads 4 models;
         Llama is gated: it fails and the queue goes on if access is not granted)
  14    profile_slow_hop.py, Qwen2.5 qids 13 and 2                   [E1]  the b1 slow path
  15    musique_check_qwen25 (n=50)                                  [D3]  read the raw answers before step 22
  16    grid c1_dose_qwen25                                          [M3]  zero vs mask dose curve
  17    chain_mistral_2wiki                                          [D1]
  18    chain_qwen3_8b_2wiki                                         [D2]
  19-20 grids c1_dose_mistral, c1_dose_qwen3_8b                      [M3]
  21    grid c2_need_qwen25                                          [E3]  graded need
  22    chain_qwen25_musique                                         [D3]
  23-24 b1_mistral_2wiki, b1_qwen3_8b_2wiki                          [D4]
  25    p2_fanin_merge_qwen3_8b_n300 (paper2-fanin)                  [F3]
  26-29 tplb_qwen25_hotpot, tplc_mistral_hotpot, gsm8k_mistral, gsm8k_qwen3_8b   [S3, S4]
  30    chain_mistral_musique                                        [D3]

Not here on purpose: the timing rerun (E2) waits for step 14's diagnosis; F1/F2/F4/S2/X2 need code first; Qwen3-4B chain
(S1) needs light tuning first.

Start it after the first queue has finished (or let it wait: it polls for a free GPU every 60 s).

For every step:
  - skip it if it is already complete (every arm file holds n unique qids; or the .summary.json exists);
  - wait until no other GPU job runs (no python run_matrix/attention_mass/timing_control/search_optuna/run.py process,
    and nvidia-smi shows under 3 GB in use), polling every 60 s;
  - stop the queue if C: has less than 15 GB free;
  - run it, with its console output saved to a per-step log;
  - verify it (qid counts per arm), copy its results into the backup folder, and go on.
A step that fails (non-zero exit code or incomplete files) is logged as FAILED and the queue continues with the next
step: the steps are independent. A rerun of the queue skips finished steps, and run_matrix.py resumes half-finished cells.

Everything is logged to C:\Users\Student5\Projects\LAKV_backup\queue_<YYYYMMDD_HHMM>\queue.log. Nothing is deleted or
moved; results are only copied.

.PARAMETER DryRun
Prints the plan: which steps are done, which would run, which files and cells exist. Runs, waits for and copies
nothing, and writes no log.

.PARAMETER StartAt
Skip every step before this number (default 1).

.PARAMETER StopAfter
Skip every step after this number (default 0 = run to the end of the list). -StartAt 58 -StopAfter 58 runs step 58
alone, then does the usual verify + backup + final log copy and exits.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File C:\Users\Student5\Projects\LAKV_wt\matrix-runner\scripts\run_queue2.ps1 -DryRun
powershell -ExecutionPolicy Bypass -File C:\Users\Student5\Projects\LAKV_wt\matrix-runner\scripts\run_queue2.ps1
#>
param(
    [switch]$DryRun,
    [int]$StartAt = 1,
    [int]$StopAfter = 0
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# ---- settings ---------------------------------------------------------------------------------------------------
$MatrixRunner = 'C:\Users\Student5\Projects\LAKV_wt\matrix-runner'
$Paper2Fanin  = 'C:\Users\Student5\Projects\LAKV_wt\paper2-fanin'
$BackupRoot   = 'C:\Users\Student5\Projects\LAKV_backup'
$PythonExe    = 'C:\Users\Student5\Projects\LAKV\.venv\Scripts\python.exe'
$PollSeconds  = 60
$MinFreeGB    = 15
$MaxIdleMiB   = 3000      # the GPU counts as free below this much memory in use
$GpuScripts   = @('run_matrix.py', 'attention_mass.py', 'timing_control.py', 'search_optuna.py', 'sweep_grid.py', 'run.py',
                  'profile_slow_hop.py', 'fanin_attention.py', 'relay_scaling.py')

$Stamp      = (Get-Date).ToString('yyyyMMdd_HHmm')
$QueueDir   = Join-Path $BackupRoot "queue2_$Stamp"
$LogPath    = Join-Path $QueueDir 'queue.log'
$script:LogReady = $false

function New-CellStep($Number, $Dir, $Cell, $Arms, $N, $Row) {
    [pscustomobject]@{ Number = $Number; Kind = 'cell'; Dir = $Dir; Name = $Cell; Row = $Row; Arms = $Arms; N = $N
                       Args = @('scripts/run_matrix.py', '--cell', $Cell); Output = "results\matrix\$Cell" }
}
function New-ScriptStep($Number, $Dir, $Name, $ArgList, $Summary, $Row) {
    [pscustomobject]@{ Number = $Number; Kind = 'script'; Dir = $Dir; Name = $Name; Row = $Row; Arms = @(); N = 0
                       Args = $ArgList; Output = $Summary }
}

function New-GridStep($Number, $Name, $Combos, $Row) {
    # done when results\grids\<name>.jsonl has one row per combination (one seed); sweep_grid.py resumes otherwise
    [pscustomobject]@{ Number = $Number; Kind = 'grid'; Dir = $MatrixRunner; Name = "grid $Name"; Row = $Row; Arms = @()
                       N = $Combos; Args = @('search/sweep_grid.py', "configs/grids/$Name.yaml")
                       Output = "results\grids\$Name.jsonl" }
}

$Qwen25  = 'Qwen/Qwen2.5-7B-Instruct'
$Mistral = 'mistralai/Mistral-7B-Instruct-v0.3'
$Qwen3   = 'Qwen/Qwen3-8B'
$fanArms = @('real', 'merge_concat', 'merge_right_aligned', 'merge_reencode', 'real_text')
$core    = @('real', 'real_text', 'none', 'wrong', 'zeroed', 'random')
$b1Arms  = @('real_text', 'real', 'wrong_text', 'wrong')

function New-MassStep($Number, $Model, $Condition, $Row, [switch]$Logits) {
    $short = $Model.Split('/')[-1]
    $argList = @('scripts/attention_mass.py', '--model', $Model, '--dataset', 'hotpotqa', '--condition', $Condition,
                 '--pct', '20', '--n', '20')
    $suffix = ''
    if ($Logits) { $argList += '--logits'; $suffix = '_logits' }
    New-ScriptStep $Number $MatrixRunner "attention_mass $short $Condition$suffix" $argList `
        "results\attention_mass\${short}_hotpotqa_${Condition}20${suffix}.summary.json" $Row
}

function New-CleanupStep($Number, $Model, $Row) {
    # frees the disk after a prospective model's runs (scripts/hf_cache_delete.py only deletes its allowlist)
    $short = $Model.Split('/')[-1]
    New-ScriptStep $Number $MatrixRunner "hf cache delete $short" `
        @('scripts/hf_cache_delete.py', '--model', $Model, '--marker', "results/attention_mass/cleanup_$short.done") `
        "results\attention_mass\cleanup_$short.done" $Row
}

$Steps = @()
$n = 1
foreach ($model in @($Qwen25, $Mistral, $Qwen3)) { $Steps += New-MassStep $n $model 'intact' 'M1'; $n++ }
# Llama-3.1-8B was removed on 7 Dec: gated, no access (it failed in the first pass).
foreach ($model in @('Qwen/Qwen3-4B', 'Qwen/Qwen3-1.7B', 'allenai/OLMo-2-1124-7B-Instruct', 'Qwen/Qwen2.5-3B-Instruct')) {
    foreach ($condition in @('zeroed', 'intact')) { $Steps += New-MassStep $n $model $condition 'M2'; $n++ }
}
$Steps += New-ScriptStep $n $MatrixRunner 'profile_slow_hop Qwen2.5-7B-Instruct' `
    @('scripts/profile_slow_hop.py', '--model', $Qwen25, '--qids', '13', '2', '--arm', 'b1_text') `
    'results\timing\profile_Qwen2.5-7B-Instruct_b1_text.json' 'E1'; $n++
$Steps += New-CellStep $n $MatrixRunner 'musique_check_qwen25' @('real', 'real_text', 'none') 50 'D3'; $n++

# ---- thesis experiments (docs/plans/THESIS_DECISION_DEC7.md), added 7 Dec, ahead of the rest ----
# X1: intact-run logits -> log Z per head and the predicted attention on zeroed slots, on every model measured so far
foreach ($model in @($Qwen25, $Mistral, $Qwen3, 'Qwen/Qwen3-4B', 'Qwen/Qwen3-1.7B', 'allenai/OLMo-2-1124-7B-Instruct',
                     'Qwen/Qwen2.5-3B-Instruct')) {
    $Steps += New-MassStep $n $model 'intact' 'X1' -Logits; $n++
}
# X2: prospective QK-norm test, predictions pre-registered in RESULTS_LOG R-022 before these run.
# No QK-norm: Phi-4-mini, SmolLM3-3B, Falcon3-7B, Granite-3.3-8B. QK-norm: EXAONE-4.0-1.2B, OLMo-2-1B, OLMoE-1B-7B,
# Apertus-8B. Each model: intact with logits, zeroed, then deleted from the HF cache (about 80 GB if all were kept).
foreach ($model in @('microsoft/Phi-4-mini-instruct', 'LGAI-EXAONE/EXAONE-4.0-1.2B', 'HuggingFaceTB/SmolLM3-3B',
                     'allenai/OLMo-2-0425-1B-Instruct', 'tiiuae/Falcon3-7B-Instruct', 'allenai/OLMoE-1B-7B-0125-Instruct',
                     'ibm-granite/granite-3.3-8b-instruct', 'swiss-ai/Apertus-8B-Instruct-2509')) {
    $Steps += New-MassStep $n $model 'intact' 'X2' -Logits; $n++
    $Steps += New-MassStep $n $model 'zeroed' 'X2'; $n++
    $Steps += New-CleanupStep $n $model 'X2'; $n++
}
# X3: fan-in shared start vs shared end, and distance without competition (n=300), then per-block attention (n=50)
$Steps += New-CellStep $n $Paper2Fanin 'p2_fanin_x3_qwen25_n300' @('merge_left_aligned', 'merge_right_gap500', 'merge_right_gap1000') 300 'X3'; $n++
$Steps += New-ScriptStep $n $Paper2Fanin 'fanin_attention Qwen2.5-7B-Instruct' `
    @('scripts/fanin_attention.py', '--model', $Qwen25, '--n', '50') `
    'results\fanin_attention\Qwen2.5-7B-Instruct_n50.summary.json' 'X3'; $n++
# X4: delegation, value error or framing? Then delegation on a second model.
$Steps += New-CellStep $n $Paper2Fanin 'deleg2_x4_qwen25_hotpot' @('real_prefix', 'real_bare_text') 100 'X4'; $n++
$Steps += New-CellStep $n $Paper2Fanin 'deleg2_mistral_hotpot' @('real', 'real_text', 'none', 'wrong', 'zeroed') 100 'X4b'; $n++
# ---- RLM block for the 9 Dec presentation (added 7 Dec evening): X4 on Mistral, full delegation audit on Qwen3-8B ----
$Steps += New-CellStep $n $Paper2Fanin 'deleg2_x4_mistral_hotpot' @('real_prefix', 'real_bare_text') 100 'R1'; $n++
$Steps += New-CellStep $n $Paper2Fanin 'deleg2_qwen3_8b_hotpot' @('real', 'real_text', 'none', 'wrong', 'zeroed', 'real_prefix', 'real_bare_text') 100 'R2'; $n++
# ---- paper-critical next (reordered 7 Dec evening): dose curves (§5), pre-registered 2Wiki equivalence (§4), Qwen3 fan-in (§6) ----
$Steps += New-GridStep $n 'c1_dose_qwen25' 10 'M3'; $n++
$Steps += New-GridStep $n 'c1_dose_mistral' 10 'M3'; $n++
$Steps += New-GridStep $n 'c1_dose_qwen3_8b' 10 'M3'; $n++
$Steps += New-CellStep $n $MatrixRunner 'b1_mistral_2wiki' $b1Arms 300 'D4'; $n++
$Steps += New-CellStep $n $MatrixRunner 'b1_qwen3_8b_2wiki' $b1Arms 300 'D4'; $n++
$Steps += New-CellStep $n $Paper2Fanin  'p2_fanin_merge_qwen3_8b_n300' $fanArms 300 'F3'; $n++
# ---- the rest of the queue (breadth) ----
$Steps += New-CellStep $n $MatrixRunner 'chain_mistral_2wiki' $core 300 'D1'; $n++
$Steps += New-CellStep $n $MatrixRunner 'chain_qwen3_8b_2wiki' $core 300 'D2'; $n++
$Steps += New-GridStep $n 'c2_need_qwen25' 12 'E3'; $n++
$Steps += New-CellStep $n $MatrixRunner 'chain_qwen25_musique' $core 300 'D3'; $n++
$Steps += New-CellStep $n $MatrixRunner 'tplb_qwen25_hotpot' @('real', 'real_text', 'none', 'wrong') 100 'S3'; $n++
$Steps += New-CellStep $n $MatrixRunner 'tplc_mistral_hotpot' @('real', 'real_text', 'none', 'wrong') 100 'S3'; $n++
$Steps += New-CellStep $n $MatrixRunner 'gsm8k_mistral' @('real', 'none', 'wrong') 100 'S4'; $n++
$Steps += New-CellStep $n $MatrixRunner 'gsm8k_qwen3_8b' @('real', 'none', 'wrong') 100 'S4'; $n++
$Steps += New-CellStep $n $MatrixRunner 'chain_mistral_musique' $core 300 'D3'; $n++
# ---- added 8 Dec evening (docs/plans/EXPERIMENT_LIST_DEC7.md N2/N3/N5a/N8/N9), after everything above ----
# N2 + N8: receiver time vs relay length (1k-8k tokens) and the fan-out table, cache vs same-content text. Timing only.
foreach ($model in @($Qwen25, $Mistral)) {
    $short = $model.Split('/')[-1]
    $Steps += New-ScriptStep $n $MatrixRunner "relay_scaling $short" `
        @('scripts/relay_scaling.py', '--model', $model, '--lengths', '1000', '2000', '4000', '8000', '--n', '5') `
        "results\relay_scaling\$short.summary.json" 'N2'; $n++
}
# N3: the "typical key" fill (meankey) on the 7B models. The CPU test on Qwen2.5-0.5B (8 Dec) rejected the anti-key fill
# (it took MORE attention than zeros) and found meankey takes 0.009 vs 0.519 for zeros, 0.147 for real slots.
foreach ($model in @($Qwen25, $Mistral)) {
    $Steps += New-MassStep $n $model 'meankey' 'N3'; $n++
}
# N5a: delegation, the sub-LM's context without its answer, on all three models (pairs with R-020/R-027/R-029)
$Steps += New-CellStep $n $Paper2Fanin 'deleg2_n5a_qwen25_hotpot' @('real_context') 100 'N5a'; $n++
$Steps += New-CellStep $n $Paper2Fanin 'deleg2_n5a_mistral_hotpot' @('real_context') 100 'N5a'; $n++
$Steps += New-CellStep $n $Paper2Fanin 'deleg2_n5a_qwen3_8b_hotpot' @('real_context') 100 'N5a'; $n++
# N9: accuracy on long relays (QuALITY), real / none / message text, then the same-content text arm
$Steps += New-CellStep $n $MatrixRunner 'n9_longctx_qwen25' @('real', 'none', 'real_text') 100 'N9'; $n++
$Steps += New-CellStep $n $MatrixRunner 'n9_b1_longctx_qwen25' @('real_text') 100 'N9'


# ---- helpers ----------------------------------------------------------------------------------------------------

function Write-Log {
    param([string]$Message)
    $line = '{0}  {1}' -f (Get-Date).ToString('yyyy-MM-dd HH:mm:ss'), $Message
    Write-Host $line
    if ($script:LogReady) { Add-Content -Path $LogPath -Value $line -Encoding UTF8 }
}

function Get-OtherGpuJobs {
    $found = @()
    foreach ($proc in Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'") {
        $cmd = $proc.CommandLine
        if (-not $cmd) { continue }
        foreach ($script in $GpuScripts) {
            if ($cmd -match [regex]::Escape($script)) { $found += $proc; break }
        }
    }
    return $found
}

function Get-GpuUsedMiB {
    try {
        $out = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null
        if ($LASTEXITCODE -eq 0 -and $out) { return [int](($out | Select-Object -First 1).Trim()) }
    } catch { }
    return -1   # unknown
}

function Wait-GpuFree {
    $first = $true
    while ($true) {
        $jobs = @(Get-OtherGpuJobs)
        $used = Get-GpuUsedMiB
        if ($jobs.Count -eq 0 -and ($used -lt 0 -or $used -lt $MaxIdleMiB)) { return }
        if ($first) {
            Write-Log ("  waiting for the GPU: {0} other job(s), {1} MiB in use (checks every {2} s)" -f $jobs.Count, $used, $PollSeconds)
            $first = $false
        }
        Start-Sleep -Seconds $PollSeconds
    }
}

function Get-FreeGB { [math]::Round((Get-PSDrive -Name C).Free / 1GB, 1) }

function Get-UniqueQids([string]$Path) {
    if (-not (Test-Path $Path)) { return -1 }
    $qids = @{}
    foreach ($line in Get-Content -Path $Path) {
        if ($line.Trim()) { $qids[[string](ConvertFrom-Json $line).qid] = $true }
    }
    return $qids.Count
}

function Get-CellReport($Step) {
    $folder = Join-Path $Step.Dir $Step.Output
    $parts = @()
    $complete = $true
    foreach ($arm in $Step.Arms) {
        $count = Get-UniqueQids (Join-Path $folder "$arm.jsonl")
        if ($count -ne $Step.N) { $complete = $false }
        $parts += ('{0}={1}' -f $arm, $(if ($count -lt 0) { 'missing' } else { $count }))
    }
    return [pscustomobject]@{ Complete = $complete; Text = ($parts -join ' ') }
}

function Get-GridRows($Step) {
    $path = Join-Path $Step.Dir $Step.Output
    if (-not (Test-Path $path)) { return 0 }
    return @(Get-Content -Path $path | Where-Object { $_.Trim() }).Count
}

function Test-StepDone($Step) {
    if ($Step.Kind -eq 'cell') { return (Get-CellReport $Step).Complete }
    if ($Step.Kind -eq 'grid') { return ((Get-GridRows $Step) -ge $Step.N) }
    return (Test-Path (Join-Path $Step.Dir $Step.Output))
}

function Invoke-Step($Step, [string]$OutFile) {
    Push-Location $Step.Dir
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'   # Python warnings on stderr must not stop the queue; the exit code decides
    try {
        # Out-Host: without it the console lines are returned with the exit code and the caller sees an array, not 0
        & $PythonExe @($Step.Args) 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $OutFile | Out-Host
        return [int]$LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previous
        Pop-Location
    }
}

function Backup-Step($Step) {
    $source = Join-Path $Step.Dir $Step.Output
    if ($Step.Kind -eq 'script') { $source = Split-Path $source -Parent }   # the whole attention_mass / timing folder
    if (-not (Test-Path $source)) { Write-Log "  backup: nothing at $source"; return }
    $worktree = Split-Path $Step.Dir -Leaf
    $relative = $source.Substring($Step.Dir.Length).TrimStart('\')
    $target = Join-Path (Join-Path $QueueDir $worktree) $relative
    New-Item -ItemType Directory -Force -Path (Split-Path $target -Parent) | Out-Null
    Copy-Item -Path $source -Destination $target -Recurse -Force
    Write-Log "  backup: copied $relative to $target"
}


# ---- main -------------------------------------------------------------------------------------------------------

try {
    $todo = @($Steps | Where-Object { $_.Number -ge $StartAt -and ($StopAfter -le 0 -or $_.Number -le $StopAfter) })
    if ($DryRun) {
        Write-Log 'DRY RUN: nothing is waited for, run or copied. No log file is written.'
        Write-Log "Log and backups would go to $QueueDir"
        Write-Log ("Free space on C: {0} GB (minimum {1}); GPU memory in use {2} MiB; other GPU jobs now: {3}" -f (Get-FreeGB), $MinFreeGB, (Get-GpuUsedMiB), @(Get-OtherGpuJobs).Count)
        $problems = 0
        foreach ($check in @($PythonExe, $MatrixRunner, $Paper2Fanin)) {
            if (-not (Test-Path $check)) { Write-Log "  MISSING: $check"; $problems++ }
        }
        foreach ($step in $todo) {
            $status = if (Test-StepDone $step) { 'DONE (would skip)' } else { 'would run' }
            $detail = ''
            if ($step.Kind -eq 'cell') {
                $yaml = Join-Path $step.Dir 'configs\matrix.yaml'
                $inYaml = [bool](Select-String -Path $yaml -Pattern "id: $($step.Name)," -SimpleMatch -Quiet)
                if (-not $inYaml) { $problems++ }
                $detail = "cell in matrix.yaml: $inYaml; " + (Get-CellReport $step).Text
            } elseif ($step.Kind -eq 'grid') {
                $gridFile = Join-Path $step.Dir $step.Args[1]
                if (-not (Test-Path $gridFile)) { $problems++ }
                $detail = "grid file exists: $(Test-Path $gridFile); rows $(Get-GridRows $step) of $($step.N)"
            } else {
                $scriptPath = Join-Path $step.Dir $step.Args[0]
                if (-not (Test-Path $scriptPath)) { $problems++ }
                $detail = "script exists: $(Test-Path $scriptPath)"
            }
            Write-Log ("{0,2}. [row {1}] {2,-42} {3}  ({4}; in {5})" -f $step.Number, $step.Row, $step.Name, $status, $detail, (Split-Path $step.Dir -Leaf))
        }
        Write-Log $(if ($problems -eq 0) { 'DRY RUN RESULT: every cell and script exists.' } else { "DRY RUN RESULT: $problems problem(s), see above." })
        exit 0
    }

    New-Item -ItemType Directory -Force -Path $QueueDir | Out-Null
    $script:LogReady = $true
    Write-Log "Queue started with $($todo.Count) step(s). Log: $LogPath"
    $env:PYTHONUNBUFFERED = '1'
    $env:PYTHONIOENCODING = 'utf-8'
    $results = @()

    foreach ($step in $todo) {
        $label = "{0}. {1} (row {2})" -f $step.Number, $step.Name, $step.Row
        if (Test-StepDone $step) {
            Write-Log "SKIP $label : already complete"
            $results += "$label : skipped (already complete)"
            continue
        }
        $free = Get-FreeGB
        if ($free -lt $MinFreeGB) {
            Write-Log "STOP: only $free GB free on C: (need $MinFreeGB). Steps from $label on were not run."
            $results += "$label : NOT RUN (disk)"
            break
        }
        Wait-GpuFree
        $outFile = Join-Path $QueueDir ("step{0:D2}_{1}.log" -f $step.Number, ($step.Name -replace '[^A-Za-z0-9_.-]', '_'))
        Write-Log "START $label in $(Split-Path $step.Dir -Leaf), console output also in $outFile"
        $started = Get-Date
        $code = Invoke-Step $step $outFile
        $minutes = [math]::Round(((Get-Date) - $started).TotalMinutes, 1)
        $ok = ($code -eq 0)
        if ($step.Kind -eq 'cell') {
            $report = Get-CellReport $step
            Write-Log "  qids per arm (want $($step.N)): $($report.Text)"
            $ok = $ok -and $report.Complete
        } elseif ($step.Kind -eq 'grid') {
            Write-Log "  grid rows (want $($step.N)): $(Get-GridRows $step)"
            $ok = $ok -and (Test-StepDone $step)
        } elseif (-not (Test-StepDone $step)) {
            Write-Log "  expected output not found: $($step.Output)"
            $ok = $false
        }
        Backup-Step $step
        $verdict = if ($ok) { 'OK' } else { "FAILED (exit code $code)" }
        Write-Log "END $label : $verdict after $minutes min"
        $results += "$label : $verdict, $minutes min"
    }

    # Final copy of the per-question logs of both worktrees (copy only).
    foreach ($dir in @($MatrixRunner, $Paper2Fanin)) {
        $source = Join-Path $dir 'logs\run_condition'
        if (Test-Path $source) {
            $target = Join-Path (Join-Path $QueueDir (Split-Path $dir -Leaf)) 'logs\run_condition'
            New-Item -ItemType Directory -Force -Path (Split-Path $target -Parent) | Out-Null
            Copy-Item -Path $source -Destination $target -Recurse -Force
            Write-Log "Final backup: copied $source"
        }
    }
    Write-Log 'SUMMARY'
    foreach ($line in $results) { Write-Log "  $line" }
    Write-Log 'DONE'
    exit 0
}
catch {
    Write-Log ('ERROR: ' + $_.Exception.Message)
    Write-Log ('  at ' + $_.InvocationInfo.PositionMessage)
    exit 1
}
