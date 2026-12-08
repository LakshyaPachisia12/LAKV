<#
.SYNOPSIS
Runs the next GPU jobs of the ARR plan one after another (docs/plans/PLAN_JAN4_ARR_RESUBMISSION.md, section 3).

.DESCRIPTION
Order (one job at a time, the GPU fits only one):
   1  ctrl512_mistral_hotpot          matrix-runner   row 1   truncation control, real + real@text
   2  ctrl512_qwen3_8b_hotpot         matrix-runner   row 1
   3  ctrl512_mistral_hotpot_audit    matrix-runner   row 1b  none + wrong at 512 (R-012 conflict)
   4  b1_qwen3_8b                     matrix-runner   row 2   content-matched cache vs text, 3rd model
   5  p2_fanin_merge_qwen25_n300      paper2-fanin    row 4   fan-in fix confirmation
   6  p2_fanin_merge_mistral_n300     paper2-fanin    row 4
   7-12 attention_mass.py, 3 models x {zeroed, masked}   row 5   zero-key mechanism
  13-14 timing_control.py, Qwen2.5 and Mistral          row 5b  controlled latency
  15  think_lite_qwen3_8b_hotpot      matrix-runner   row 5d  thinking mode
  16  deleg2_qwen25_hotpot            paper2-fanin    row 7   delegation v2

Not in the queue on purpose (they need a decision first): Qwen3-4B (tuning, then the text = cache share step by hand),
chain_qwen3_8b_2wiki (waits for the 512-token decision), the remaining tier-1 models.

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

.EXAMPLE
powershell -ExecutionPolicy Bypass -File C:\Users\Student5\Projects\LAKV_wt\matrix-runner\scripts\run_queue.ps1 -DryRun
powershell -ExecutionPolicy Bypass -File C:\Users\Student5\Projects\LAKV_wt\matrix-runner\scripts\run_queue.ps1
#>
param(
    [switch]$DryRun,
    [int]$StartAt = 1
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
$GpuScripts   = @('run_matrix.py', 'attention_mass.py', 'timing_control.py', 'search_optuna.py', 'sweep_grid.py', 'run.py')

$Stamp      = (Get-Date).ToString('yyyyMMdd_HHmm')
$QueueDir   = Join-Path $BackupRoot "queue_$Stamp"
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

$Qwen25  = 'Qwen/Qwen2.5-7B-Instruct'
$Mistral = 'mistralai/Mistral-7B-Instruct-v0.3'
$Qwen3   = 'Qwen/Qwen3-8B'
$fanArms = @('real', 'merge_concat', 'merge_right_aligned', 'merge_reencode', 'real_text')

$Steps = @(
    (New-CellStep 1 $MatrixRunner 'ctrl512_mistral_hotpot'       @('real', 'real_text') 100 '1'),
    (New-CellStep 2 $MatrixRunner 'ctrl512_qwen3_8b_hotpot'      @('real', 'real_text') 100 '1'),
    (New-CellStep 3 $MatrixRunner 'ctrl512_mistral_hotpot_audit' @('none', 'wrong') 100 '1b'),
    (New-CellStep 4 $MatrixRunner 'b1_qwen3_8b'                  @('real_text', 'real', 'wrong_text', 'wrong') 300 '2'),
    (New-CellStep 5 $Paper2Fanin  'p2_fanin_merge_qwen25_n300'   $fanArms 300 '4'),
    (New-CellStep 6 $Paper2Fanin  'p2_fanin_merge_mistral_n300'  $fanArms 300 '4')
)
$n = 7
foreach ($model in @($Qwen25, $Mistral, $Qwen3)) {
    foreach ($condition in @('zeroed', 'masked')) {
        $short = $model.Split('/')[-1]
        $Steps += New-ScriptStep $n $MatrixRunner "attention_mass $short $condition" `
            @('scripts/attention_mass.py', '--model', $model, '--dataset', 'hotpotqa', '--condition', $condition, '--pct', '20', '--n', '20') `
            "results\attention_mass\${short}_hotpotqa_${condition}20.summary.json" '5'
        $n++
    }
}
foreach ($model in @($Qwen25, $Mistral)) {
    $short = $model.Split('/')[-1]
    $Steps += New-ScriptStep $n $MatrixRunner "timing_control $short" `
        @('scripts/timing_control.py', '--model', $model, '--n', '50') "results\timing\${short}_hotpotqa_n50.summary.json" '5b'
    $n++
}
$Steps += New-CellStep $n $MatrixRunner 'think_lite_qwen3_8b_hotpot' @('real', 'none') 100 '5d'; $n++
$Steps += New-CellStep $n $Paper2Fanin  'deleg2_qwen25_hotpot' @('real', 'real_text', 'none', 'wrong', 'zeroed') 100 '7'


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

function Test-StepDone($Step) {
    if ($Step.Kind -eq 'cell') { return (Get-CellReport $Step).Complete }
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
    $todo = @($Steps | Where-Object { $_.Number -ge $StartAt })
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
