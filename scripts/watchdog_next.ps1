<#
.SYNOPSIS
Waits for the running 2Wiki job to finish, backs up the results, then runs the next cells one after another.

.DESCRIPTION
Steps, each logged with a timestamp to C:\Users\Student5\Projects\LAKV_backup\watchdog_<YYYYMMDD_HHMM>.log:
  1. Wait until no python process runs run_matrix.py with chain_qwen25_2wiki (checks every 60 s, gives up after 8 hours).
  2. Verify the six arm files of chain_qwen25_2wiki exist and each holds 300 unique qids. If not: stop.
  3. Copy results and logs into LAKV_backup\after_2wiki_<timestamp>\ (copy only).
  4. Check free space on C: (stop below 15 GB).
  5. Run b5_fanin_iso_qwen25, then b1_qwen25, one at a time. A non-zero exit code stops everything.
  6. Run scripts\check_wrong_vs_none.py --cell chain_qwen25_2wiki from the audit_checks worktree.
  7. Log DONE.

It never starts, stops or touches the 2Wiki job, and never deletes or moves anything.

.PARAMETER DryRun
Prints what it would do and checks that the files and commands of steps 2 and 5 exist. It does not wait, copy or run
any cell, and it writes no log file.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File C:\Users\Student5\Projects\LAKV_wt\audit_checks\scripts\watchdog_next.ps1 -DryRun
powershell -ExecutionPolicy Bypass -File C:\Users\Student5\Projects\LAKV_wt\audit_checks\scripts\watchdog_next.ps1
#>
param(
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# ---- settings ---------------------------------------------------------------------------------------------------
$MatrixRunnerDir = 'C:\Users\Student5\Projects\LAKV_wt\matrix-runner'
$AuditChecksDir  = 'C:\Users\Student5\Projects\LAKV_wt\audit_checks'
$BackupRoot      = 'C:\Users\Student5\Projects\LAKV_backup'
$PythonExe       = 'C:\Users\Student5\Projects\LAKV\.venv\Scripts\python.exe'

$WatchedCell     = 'chain_qwen25_2wiki'
$Arms            = @('real', 'none', 'wrong', 'zeroed', 'random', 'real_text')
$ExpectedQids    = 300
$NextCells       = @('b5_fanin_iso_qwen25', 'b1_qwen25')   # in this order
$PollSeconds     = 60
$MaxWaitHours    = 8
$MinFreeGB       = 15

# Folders copied in step 3, relative to the matrix-runner folder. results\matrix_pools is NOT in this list.
$BackupSources   = @('results\matrix', 'results\matrix_smoke', 'logs\run_condition', 'logs\a1_20261201_102526',
                     'search\studies')

$StartTime       = Get-Date
$Stamp           = $StartTime.ToString('yyyyMMdd_HHmm')
$LogPath         = Join-Path $BackupRoot "watchdog_$Stamp.log"
$AfterDir        = Join-Path $BackupRoot "after_2wiki_$Stamp"
$script:LogReady = $false


# ---- helpers ----------------------------------------------------------------------------------------------------

function Write-Log {
    param([string]$Message)
    $line = '{0}  {1}' -f (Get-Date).ToString('yyyy-MM-dd HH:mm:ss'), $Message
    Write-Host $line
    if ($script:LogReady) {
        Add-Content -Path $LogPath -Value $line -Encoding UTF8
    }
}

function Stop-Watchdog {
    param([string]$Reason)
    Write-Log "STOP: $Reason"
    exit 1
}

function Get-RunMatrixProcesses {
    # Python processes whose command line holds both run_matrix.py and the watched cell.
    $found = @()
    $all = Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'"
    foreach ($proc in $all) {
        $cmd = $proc.CommandLine
        if ($cmd -and $cmd.Contains('run_matrix.py') -and $cmd.Contains($WatchedCell)) {
            $found += $proc
        }
    }
    return $found
}

function Get-ArmReport {
    # {Arm, Exists, Rows, UniqueQids} for each arm file of the watched cell. Read only.
    $folder = Join-Path $MatrixRunnerDir "results\matrix\$WatchedCell"
    $reports = @()
    foreach ($arm in $Arms) {
        $path = Join-Path $folder "$arm.jsonl"
        $rows = 0
        $unique = 0
        $exists = Test-Path $path
        if ($exists) {
            $qids = @()
            foreach ($line in Get-Content -Path $path) {
                if ($line.Trim()) {
                    $qids += (ConvertFrom-Json $line).qid
                }
            }
            $rows = $qids.Count
            $unique = @($qids | Sort-Object -Unique).Count
        }
        $reports += [pscustomobject]@{ Arm = $arm; Exists = $exists; Rows = $rows; UniqueQids = $unique }
    }
    return $reports
}

function Get-FolderStats {
    param([string]$Path)
    $files = @(Get-ChildItem -Path $Path -Recurse -File -Force)
    $sum = ($files | Measure-Object -Property Length -Sum).Sum
    if ($null -eq $sum) { $sum = 0 }
    return [pscustomobject]@{ Files = $files.Count; MB = [math]::Round($sum / 1MB, 1) }
}

function Get-FreeGB {
    return [math]::Round((Get-PSDrive -Name C).Free / 1GB, 1)
}

function Invoke-Logged {
    # Runs one python command, shows its output on screen, and also saves it to $OutFile. Returns the exit code.
    param([string]$WorkDir, [string[]]$Arguments, [string]$OutFile)
    Push-Location $WorkDir
    $previous = $ErrorActionPreference
    # Windows PowerShell 5.1 turns the stderr text of a native program into errors. Python writes warnings to stderr,
    # so errors must not stop this call. The exit code decides.
    $ErrorActionPreference = 'Continue'
    try {
        & $PythonExe @Arguments 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $OutFile
        return $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previous
        Pop-Location
    }
}


# ---- the steps --------------------------------------------------------------------------------------------------

function Step-Wait {
    Write-Log "STEP 1: wait for run_matrix.py $WatchedCell to finish (poll every $PollSeconds s, give up after $MaxWaitHours h)"
    $deadline = (Get-Date).AddHours($MaxWaitHours)
    while ($true) {
        $running = @(Get-RunMatrixProcesses)
        if ($running.Count -eq 0) {
            Write-Log 'STEP 1: the job is not running (any more)'
            return
        }
        if ((Get-Date) -gt $deadline) {
            Stop-Watchdog "still running after $MaxWaitHours hours (pid $($running[0].ProcessId)). Nothing else was started."
        }
        Write-Log ("STEP 1: still running, pid {0}. Next check in {1} s" -f $running[0].ProcessId, $PollSeconds)
        Start-Sleep -Seconds $PollSeconds
    }
}

function Step-Verify {
    Write-Log "STEP 2: verify the six arm files of $WatchedCell ($ExpectedQids unique qids each)"
    $problems = @()
    foreach ($report in Get-ArmReport) {
        Write-Log ("  {0,-10} exists={1} rows={2} unique qids={3}" -f $report.Arm, $report.Exists, $report.Rows, $report.UniqueQids)
        if (-not $report.Exists) {
            $problems += "$($report.Arm): file missing"
        }
        elseif ($report.UniqueQids -ne $ExpectedQids) {
            $problems += "$($report.Arm): $($report.UniqueQids) unique qids, want $ExpectedQids"
        }
    }
    if ($problems.Count -gt 0) {
        Stop-Watchdog ('2Wiki results are not complete: ' + ($problems -join '; '))
    }
    Write-Log 'STEP 2: all six arm files are complete'
}

function Step-Backup {
    Write-Log "STEP 3: copy results and logs to $AfterDir (copy only; matrix_pools and model weights are not copied)"
    New-Item -ItemType Directory -Force -Path $AfterDir | Out-Null
    foreach ($relative in $BackupSources) {
        $source = Join-Path $MatrixRunnerDir $relative
        $target = Join-Path $AfterDir $relative
        if (-not (Test-Path $source)) {
            Write-Log "  skipped (not found): $source"
            continue
        }
        New-Item -ItemType Directory -Force -Path (Split-Path $target -Parent) | Out-Null
        Copy-Item -Path $source -Destination $target -Recurse
        $stats = Get-FolderStats -Path $target
        Write-Log ("  copied {0}: {1} files, {2} MB" -f $relative, $stats.Files, $stats.MB)
    }
    $total = Get-FolderStats -Path $AfterDir
    Write-Log ("STEP 3: backup done, {0} files, {1} MB in total" -f $total.Files, $total.MB)
}

function Step-DiskCheck {
    $free = Get-FreeGB
    Write-Log "STEP 4: free space on C: is $free GB (minimum $MinFreeGB GB)"
    if ($free -lt $MinFreeGB) {
        Stop-Watchdog "only $free GB free on C:, need at least $MinFreeGB GB. No cell was started."
    }
}

function Step-RunCells {
    foreach ($cell in $NextCells) {
        $outFile = Join-Path $AfterDir "run_$cell.log"
        Write-Log "STEP 5: start $cell (console output also goes to $outFile)"
        $code = Invoke-Logged -WorkDir $MatrixRunnerDir -Arguments @('scripts/run_matrix.py', '--cell', $cell) -OutFile $outFile
        Write-Log "STEP 5: $cell ended with exit code $code"
        if ($code -ne 0) {
            Stop-Watchdog "$cell failed with exit code $code. The next cell was not started. See $outFile"
        }
    }
}

function Step-CheckWrongVsNone {
    $outFile = Join-Path $AfterDir "wrong_vs_none_$WatchedCell.txt"
    Write-Log "STEP 6: scripts\check_wrong_vs_none.py --cell $WatchedCell (output also goes to $outFile)"
    $code = Invoke-Logged -WorkDir $AuditChecksDir -Arguments @('scripts/check_wrong_vs_none.py', '--cell', $WatchedCell) -OutFile $outFile
    Write-Log "STEP 6: ended with exit code $code"
    if ($code -ne 0) {
        Stop-Watchdog "check_wrong_vs_none.py failed with exit code $code. See $outFile"
    }
}

function Test-DryRun {
    Write-Log 'DRY RUN: nothing is waited for, copied or run. No log file is written.'
    $missing = 0

    Write-Log "Log file would be:      $LogPath"
    Write-Log "Backup folder would be: $AfterDir"

    Write-Log 'Step 1 would poll Win32_Process for python with run_matrix.py and the watched cell. Right now:'
    $running = @(Get-RunMatrixProcesses)
    if ($running.Count -gt 0) {
        Write-Log ("  the 2Wiki job IS running (pid {0}). The real run would wait for it." -f $running[0].ProcessId)
    }
    else {
        Write-Log '  no such process is running (the real run would go straight to step 2).'
    }

    Write-Log 'Step 2 reads these files and counts unique qids (read only, shown as information):'
    foreach ($report in Get-ArmReport) {
        Write-Log ("  {0,-10} exists={1} rows={2} unique qids={3} (want {4})" -f $report.Arm, $report.Exists, $report.Rows, $report.UniqueQids, $ExpectedQids)
        if (-not $report.Exists) { $missing++ }
    }

    Write-Log 'Step 3 would copy (to the folder above):'
    foreach ($relative in $BackupSources) {
        $source = Join-Path $MatrixRunnerDir $relative
        $found = Test-Path $source
        Write-Log "  $source  exists=$found"
        if (-not $found) { $missing++ }
    }

    Write-Log ("Step 4 would check free space on C: now {0} GB, minimum {1} GB" -f (Get-FreeGB), $MinFreeGB)

    Write-Log "Step 5 would run, in order, from $MatrixRunnerDir :"
    $matrixYaml = Join-Path $MatrixRunnerDir 'configs\matrix.yaml'
    foreach ($cell in $NextCells) {
        Write-Log "  & `"$PythonExe`" scripts/run_matrix.py --cell $cell"
        $inYaml = [bool](Select-String -Path $matrixYaml -Pattern "id: $cell," -SimpleMatch -Quiet)
        Write-Log "    cell id found in configs\matrix.yaml: $inYaml"
        if (-not $inYaml) { $missing++ }
    }
    $checks = @(
        @{ Label = 'python.exe';       Path = $PythonExe },
        @{ Label = 'run_matrix.py';    Path = (Join-Path $MatrixRunnerDir 'scripts\run_matrix.py') },
        @{ Label = 'check script';     Path = (Join-Path $AuditChecksDir 'scripts\check_wrong_vs_none.py') }
    )
    foreach ($check in $checks) {
        $found = Test-Path $check.Path
        Write-Log ("  {0,-14} exists={1}  {2}" -f $check.Label, $found, $check.Path)
        if (-not $found) { $missing++ }
    }

    Write-Log "Step 6 would run: & `"$PythonExe`" scripts/check_wrong_vs_none.py --cell $WatchedCell   (in $AuditChecksDir)"
    $free = Get-FreeGB
    if ($free -lt $MinFreeGB) {
        Write-Log "  WARNING: free space $free GB is below $MinFreeGB GB, step 4 would stop the real run."
    }
    if ($missing -gt 0) {
        Write-Log "DRY RUN RESULT: $missing item(s) missing or not found (the 2Wiki files may be incomplete while the job still runs)."
    }
    else {
        Write-Log 'DRY RUN RESULT: every file and command that steps 2 and 5 need exists.'
    }
}


# ---- main -------------------------------------------------------------------------------------------------------

try {
    if ($DryRun) {
        Test-DryRun
        exit 0
    }

    New-Item -ItemType Directory -Force -Path $BackupRoot | Out-Null
    $script:LogReady = $true
    Write-Log "Watchdog started. Log: $LogPath"

    $env:PYTHONUNBUFFERED = '1'
    $env:PYTHONIOENCODING = 'utf-8'

    Step-Wait
    Step-Verify
    Step-Backup
    Step-DiskCheck
    Step-RunCells
    Step-CheckWrongVsNone

    Write-Log 'DONE'
    exit 0
}
catch {
    Write-Log ("ERROR: " + $_.Exception.Message)
    Write-Log ("  at " + $_.InvocationInfo.PositionMessage)
    exit 1
}
