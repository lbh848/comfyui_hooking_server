# Keep this script ASCII-only, without BOM.
param(
    [switch]$Force,
    [string]$Repository = 'https://github.com/lbh848/comfyui_hooking_server',
    [string]$Branch = 'main'
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$OutputEncoding = [Console]::OutputEncoding

$installRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\..'))
$launcherName = 'Comfy' + [char]0xACF5 + [char]0xBC29

if ([string]::IsNullOrWhiteSpace($Repository) -or $Repository.StartsWith('-')) {
    throw "Invalid repository URL: $Repository"
}
if ([string]::IsNullOrWhiteSpace($Branch) -or $Branch -match '\s' -or $Branch.StartsWith('-')) {
    throw "Invalid branch name: $Branch"
}

$serverMarker = Join-Path $installRoot 'src\settings_server.py'
if (-not (Test-Path -LiteralPath $serverMarker -PathType Leaf)) {
    throw "This folder does not look like a Comfy Workshop installation: $installRoot"
}

function Find-GitExecutable {
    $command = Get-Command git.exe -ErrorAction SilentlyContinue
    if ($command -and $command.Source) {
        return $command.Source
    }
    $candidates = New-Object System.Collections.Generic.List[string]
    if ($env:LOCALAPPDATA) { $candidates.Add((Join-Path $env:LOCALAPPDATA 'Programs\Git\cmd\git.exe')) }
    if ($env:ProgramFiles) { $candidates.Add((Join-Path $env:ProgramFiles 'Git\cmd\git.exe')) }
    if ($env:ProgramW6432) { $candidates.Add((Join-Path $env:ProgramW6432 'Git\cmd\git.exe')) }
    if (${env:ProgramFiles(x86)}) { $candidates.Add((Join-Path ${env:ProgramFiles(x86)} 'Git\cmd\git.exe')) }
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            return $candidate
        }
    }
    throw 'Git for Windows was not found. Install Git from https://git-scm.com/download/win and run repair_git_update.bat again.'
}

function Assert-InstallationNotRunning([string]$RootPath) {
    $prefix = $RootPath.TrimEnd('\') + '\'
    $ignoredPids = New-Object 'System.Collections.Generic.HashSet[int]'
    [void]$ignoredPids.Add($PID)

    try {
        $processes = @(Get-CimInstance Win32_Process -ErrorAction Stop)
        $byPid = @{}
        foreach ($proc in $processes) {
            $byPid[[int]$proc.ProcessId] = $proc
        }
        $current = $PID
        while ($byPid.ContainsKey($current)) {
            $parent = [int]$byPid[$current].ParentProcessId
            if ($parent -le 0 -or -not $ignoredPids.Add($parent)) {
                break
            }
            $current = $parent
        }
        foreach ($proc in $processes) {
            $procId = [int]$proc.ProcessId
            if ($ignoredPids.Contains($procId)) {
                continue
            }
            $exePath = [string]$proc.ExecutablePath
            if (-not [string]::IsNullOrWhiteSpace($exePath) -and
                $exePath.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
                throw "A process inside this installation is still running ($($proc.Name), PID $procId). Close Comfy Workshop completely and try again."
            }
            $cmdLine = [string]$proc.CommandLine
            $posixRoot = $RootPath.TrimEnd('\').Replace('\', '/')
            if (-not [string]::IsNullOrWhiteSpace($cmdLine) -and
                ($cmdLine.IndexOf((Join-Path $RootPath 'src\settings_server.py'), [StringComparison]::OrdinalIgnoreCase) -ge 0 -or
                 $cmdLine.IndexOf((Join-Path $RootPath 'src\run_settings.ps1'), [StringComparison]::OrdinalIgnoreCase) -ge 0 -or
                 ($proc.Name -ieq 'git.exe' -and
                  ($cmdLine.IndexOf($RootPath.TrimEnd('\'), [StringComparison]::OrdinalIgnoreCase) -ge 0 -or
                   $cmdLine.IndexOf($posixRoot, [StringComparison]::OrdinalIgnoreCase) -ge 0)))) {
                throw "A Comfy Workshop or Git process appears to be running ($($proc.Name), PID $procId). Close Comfy Workshop completely and try again."
            }
        }
        return
    } catch {
        if ($_.Exception.Message -like '*still running*' -or $_.Exception.Message -like '*appears to be running*') {
            throw
        }
    }

    # Fallback if CIM/WMI query is unavailable.
    foreach ($proc in @(Get-Process -ErrorAction SilentlyContinue)) {
        if ($ignoredPids.Contains($proc.Id)) {
            continue
        }
        try {
            $exePath = $proc.MainModule.FileName
            if ($exePath -and $exePath.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
                throw "A process inside this installation is still running ($($proc.ProcessName), PID $($proc.Id)). Close Comfy Workshop completely and try again."
            }
        } catch {
            if ($_.Exception.Message -like '*still running*') {
                throw
            }
        }
    }
    try {
        $status = Invoke-RestMethod 'http://127.0.0.1:28201/api/setting/status' -TimeoutSec 2
        if ($status.name -eq $launcherName -and $status.mode -eq 'settings') {
            throw 'Comfy Workshop is currently running on port 28201. Close Comfy Workshop completely and try again.'
        }
    } catch {
        if ($_.Exception.Message -like '*currently running*') {
            throw
        }
    }
}

$gitExe = Find-GitExecutable
$safeDir = $installRoot.TrimEnd('\').Replace('\', '/')
$parentDir = Split-Path -Parent $installRoot
$baseGitArgs = @('-c', "safe.directory=$safeDir", '-c', 'core.longpaths=true')

function Invoke-GitCapture {
    param(
        [string[]]$GitArgs,
        [switch]$AllowFailure
    )
    $allArgs = $baseGitArgs + $GitArgs
    $prevEap = $ErrorActionPreference
    $prevCeiling = $env:GIT_CEILING_DIRECTORIES
    $ErrorActionPreference = 'Continue'
    try {
        if (-not [string]::IsNullOrWhiteSpace($parentDir)) {
            $env:GIT_CEILING_DIRECTORIES = $parentDir
        }
        Push-Location -LiteralPath $installRoot
        try {
            $lines = @(& $gitExe @allArgs 2>$null)
            $code = $LASTEXITCODE
        } finally {
            Pop-Location
        }
    } finally {
        if ($null -eq $prevCeiling) { Remove-Item Env:GIT_CEILING_DIRECTORIES -ErrorAction SilentlyContinue }
        else { $env:GIT_CEILING_DIRECTORIES = $prevCeiling }
        $ErrorActionPreference = $prevEap
    }
    if ($code -ne 0 -and -not $AllowFailure) {
        throw "Git command failed (exit code $code): git $($GitArgs -join ' ')"
    }
    return [PSCustomObject]@{
        ExitCode = $code
        Lines    = $lines
    }
}

function Invoke-GitStream {
    param(
        [string[]]$GitArgs
    )
    $allArgs = $baseGitArgs + $GitArgs
    $prevEap = $ErrorActionPreference
    $prevCeiling = $env:GIT_CEILING_DIRECTORIES
    $ErrorActionPreference = 'Continue'
    try {
        if (-not [string]::IsNullOrWhiteSpace($parentDir)) {
            $env:GIT_CEILING_DIRECTORIES = $parentDir
        }
        Push-Location -LiteralPath $installRoot
        try {
            & $gitExe @allArgs
            $code = $LASTEXITCODE
        } finally {
            Pop-Location
        }
    } finally {
        if ($null -eq $prevCeiling) { Remove-Item Env:GIT_CEILING_DIRECTORIES -ErrorAction SilentlyContinue }
        else { $env:GIT_CEILING_DIRECTORIES = $prevCeiling }
        $ErrorActionPreference = $prevEap
    }
    if ($code -ne 0) {
        throw "Git command failed (exit code $code): git $($GitArgs -join ' ')"
    }
}

function Test-EolOnlyChange([string]$StatusCode, [string]$RelativePath) {
    if ($StatusCode -ne ' M') {
        return $false
    }
    $cached = Invoke-GitCapture -GitArgs @('diff', '--cached', '--no-ext-diff', '--', $RelativePath)
    if ($cached.Lines.Count -gt 0) {
        return $false
    }
    $worktree = Invoke-GitCapture -GitArgs @('diff', '--ignore-cr-at-eol', '--no-ext-diff', 'HEAD', '--', $RelativePath)
    return ($worktree.Lines.Count -eq 0)
}

function Get-DirtyTrackedChanges {
    $status = Invoke-GitCapture -GitArgs @('-c', 'core.quotepath=false', 'status', '--porcelain=v1', '--untracked-files=no')
    $records = New-Object System.Collections.Generic.List[object]
    foreach ($line in $status.Lines) {
        if ([string]::IsNullOrEmpty($line) -or $line.Length -lt 4) {
            continue
        }
        $xy = $line.Substring(0, 2)
        $rest = $line.Substring(3)
        $paths = New-Object System.Collections.Generic.List[string]
        if (($xy[0] -eq 'R' -or $xy[0] -eq 'C' -or $xy[1] -eq 'R' -or $xy[1] -eq 'C') -and $rest.Contains(' -> ')) {
            $splitIndex = $rest.IndexOf(' -> ')
            $paths.Add($rest.Substring(0, $splitIndex))
            $paths.Add($rest.Substring($splitIndex + 4))
        } else {
            if (Test-EolOnlyChange -StatusCode $xy -RelativePath $rest) {
                continue
            }
            $paths.Add($rest)
        }
        $records.Add([PSCustomObject]@{
            Line  = $line
            Paths = $paths.ToArray()
        })
    }
    return , $records.ToArray()
}

function New-RepairBackupDir([string]$Prefix) {
    $backupRoot = Join-Path $installRoot 'data\update_backup'
    if (Test-Path -LiteralPath $backupRoot) {
        $item = Get-Item -LiteralPath $backupRoot -Force
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw "Refusing to write backup through a symlink or junction: $backupRoot"
        }
    }
    [IO.Directory]::CreateDirectory($backupRoot) | Out-Null
    $stamp = (Get-Date).ToString('yyyy-MM-dd_HHmmss')
    $candidate = Join-Path $backupRoot ("$Prefix-$stamp")
    if (Test-Path -LiteralPath $candidate) {
        $candidate = Join-Path $backupRoot ("$Prefix-$stamp-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
    }
    [IO.Directory]::CreateDirectory($candidate) | Out-Null
    return $candidate
}

function Backup-TrackedChanges([object[]]$DirtyRecords) {
    $backupDir = New-RepairBackupDir 'git-repair'
    $filesRoot = Join-Path $backupDir 'files'
    [IO.Directory]::CreateDirectory($filesRoot) | Out-Null

    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
    foreach ($record in $DirtyRecords) {
        foreach ($relPosix in $record.Paths) {
            if (-not $seen.Add($relPosix)) {
                continue
            }
            $relWindows = $relPosix.Replace('/', '\')
            $source = Join-Path $installRoot $relWindows
            if (Test-Path -LiteralPath $source -PathType Leaf) {
                $dest = Join-Path $filesRoot $relWindows
                $destParent = Split-Path -Parent $dest
                [IO.Directory]::CreateDirectory($destParent) | Out-Null
                Copy-Item -LiteralPath $source -Destination $dest -Force
            }
        }
    }

    $patchResult = Invoke-GitCapture -GitArgs @('diff', '--binary', '--full-index', 'HEAD', '--')
    $patchPath = Join-Path $backupDir 'local_changes.patch'
    [IO.File]::WriteAllText($patchPath, (($patchResult.Lines -join "`n") + "`n"), (New-Object System.Text.UTF8Encoding($false)))
    return $backupDir
}

function Assert-ReleaseStorageSafe([string]$TargetRef) {
    $tree = Invoke-GitCapture -GitArgs @('-c', 'core.quotepath=false', 'ls-tree', '-r', '--name-only', $TargetRef)
    foreach ($entry in $tree.Lines) {
        if ([string]::IsNullOrWhiteSpace($entry)) {
            continue
        }
        if (($entry.StartsWith('config/') -or $entry.StartsWith('data/')) -and
            $entry -ne 'config/.gitkeep' -and $entry -ne 'data/.gitkeep') {
            throw "Refusing to checkout remote ref because it tracks user storage path: $entry"
        }
    }
}

Write-Host "Installation folder : $installRoot"
Write-Host "Target repository   : $Repository ($Branch)"
Write-Host "Git executable      : $gitExe"
Write-Host ''

Assert-InstallationNotRunning -RootPath $installRoot

$gitEntry = Join-Path $installRoot '.git'
$hasHead = $false
$createdFreshGit = $false
$checkoutCompleted = $false
$dirtyRecords = @()

if (Test-Path -LiteralPath $gitEntry -PathType Leaf) {
    throw "This folder uses a linked .git file rather than a standalone repository: $gitEntry"
}

$indexLock = Join-Path $gitEntry 'index.lock'
if (Test-Path -LiteralPath $indexLock -PathType Leaf) {
    if ($Force) {
        Write-Host "Removing stale Git lock file: $indexLock"
        Remove-Item -LiteralPath $indexLock -Force
    } else {
        throw "A stale Git lock file exists: $indexLock. Confirm no Git process is running, then delete it or run repair_git_update.bat --force."
    }
}

try {
    if (Test-Path -LiteralPath $gitEntry -PathType Container) {
        $insideCheck = Invoke-GitCapture -GitArgs @('rev-parse', '--is-inside-work-tree') -AllowFailure
        $topCheck = Invoke-GitCapture -GitArgs @('rev-parse', '--show-toplevel') -AllowFailure
        $configCheck = Invoke-GitCapture -GitArgs @('config', '--local', '--list') -AllowFailure
        $topMatches = $false
        if ($topCheck.ExitCode -eq 0 -and @($topCheck.Lines).Count -gt 0) {
            $resolvedTop = [IO.Path]::GetFullPath($topCheck.Lines[-1].Trim().Replace('/', '\')).TrimEnd('\')
            $topMatches = $resolvedTop.Equals($installRoot.TrimEnd('\'), [StringComparison]::OrdinalIgnoreCase)
        }
        if ($insideCheck.ExitCode -ne 0 -or ($insideCheck.Lines -join '').Trim() -ne 'true' -or -not $topMatches -or $configCheck.ExitCode -ne 0) {
            $backupDir = New-RepairBackupDir 'broken-git'
            $brokenTarget = Join-Path $backupDir '.git'
            Write-Host "[1/5] Existing .git metadata is corrupted. Moving it to: $brokenTarget"
            Move-Item -LiteralPath $gitEntry -Destination $brokenTarget
            Invoke-GitStream -GitArgs @('init')
            $createdFreshGit = $true
        } else {
            Write-Host '[1/5] Existing .git repository detected.'
            $headCheck = Invoke-GitCapture -GitArgs @('rev-parse', '--verify', 'HEAD') -AllowFailure
            if ($headCheck.ExitCode -eq 0) {
                $hasHead = $true
                $dirtyRecords = @(Get-DirtyTrackedChanges)
            }
        }
    } else {
        Write-Host '[1/5] .git folder is missing (for example, ZIP download). Initializing Git repository...'
        Invoke-GitStream -GitArgs @('init')
        $createdFreshGit = $true
    }

    $remoteRef = "refs/remotes/origin/$Branch"
    Write-Host "[2/5] Fetching $Branch from $Repository..."
    Invoke-GitStream -GitArgs @('fetch', $Repository, "+refs/heads/${Branch}:${remoteRef}")

    $revParse = Invoke-GitCapture -GitArgs @('rev-parse', $remoteRef)
    $targetCommit = if ($revParse.Lines.Count -gt 0) { $revParse.Lines[-1].Trim() } else { '' }
    if ([string]::IsNullOrWhiteSpace($targetCommit)) {
        throw "Could not resolve commit for $remoteRef."
    }

    Write-Host '[3/5] Verifying release safety and local repository state...'
    Assert-ReleaseStorageSafe -TargetRef $remoteRef

    if ($hasHead) {
        $ancestorCheck = Invoke-GitCapture -GitArgs @('merge-base', '--is-ancestor', 'HEAD', $remoteRef) -AllowFailure
        if ($ancestorCheck.ExitCode -ne 0) {
            throw "Local commits exist that are not on origin/$Branch. Stopping so local commits are not overwritten."
        }
        if (@($dirtyRecords).Count -gt 0) {
            if (-not $Force) {
                Write-Host ''
                Write-Host 'Modified tracked files detected:'
                $dirtyRecords | Select-Object -First 20 | ForEach-Object { Write-Host "  $($_.Line)" }
                if (@($dirtyRecords).Count -gt 20) {
                    Write-Host "  ... and $(@($dirtyRecords).Count - 20) more."
                }
                Write-Host ''
                throw "Tracked files have local modifications. Commit them first, or run repair_git_update.bat --force to back them up under data\update_backup and reset."
            }
            $backupDir = Backup-TrackedChanges -DirtyRecords $dirtyRecords
            Write-Host "Backed up $(@($dirtyRecords).Count) modified tracked item(s) to: $backupDir"
        }
    }

    Write-Host '[4/5] Configuring long paths and official origin remote...'
    Invoke-GitStream -GitArgs @('config', 'core.longpaths', 'true')
    Invoke-GitStream -GitArgs @('config', 'remote.origin.url', $Repository)
    Invoke-GitStream -GitArgs @('config', 'remote.origin.fetch', '+refs/heads/*:refs/remotes/origin/*')

    Write-Host "[5/5] Switching branch '$Branch' to origin/$Branch ($($targetCommit.Substring(0, [Math]::Min(12, $targetCommit.Length))))..."
    Invoke-GitStream -GitArgs @('checkout', '-f', '-B', $Branch, "origin/$Branch")
    Invoke-GitStream -GitArgs @('branch', "--set-upstream-to=origin/$Branch", $Branch)
    $checkoutCompleted = $true
} finally {
    if ($createdFreshGit -and -not $checkoutCompleted -and (Test-Path -LiteralPath $gitEntry -PathType Container)) {
        try {
            Remove-Item -LiteralPath $gitEntry -Recurse -Force -ErrorAction SilentlyContinue
        } catch {
        }
    }
}

$branchResult = Invoke-GitCapture -GitArgs @('branch', '--show-current')
$headResult = Invoke-GitCapture -GitArgs @('rev-parse', 'HEAD')
$originResult = Invoke-GitCapture -GitArgs @('remote', 'get-url', 'origin')
$actualBranch = if ($branchResult.Lines.Count -gt 0) { $branchResult.Lines[-1].Trim() } else { '' }
$actualHead = if ($headResult.Lines.Count -gt 0) { $headResult.Lines[-1].Trim() } else { '' }
$actualOrigin = if ($originResult.Lines.Count -gt 0) { $originResult.Lines[-1].Trim() } else { '' }

if ($actualBranch -ne $Branch -or $actualHead -ne $targetCommit) {
    throw "Post-repair verification failed: branch=$actualBranch, head=$actualHead, expected=$targetCommit"
}

Write-Host ''
Write-Host "Branch : $actualBranch"
Write-Host "Commit : $($actualHead.Substring(0, [Math]::Min(12, $actualHead.Length)))"
Write-Host "Origin : $actualOrigin"
Write-Host 'Preserved user folders: config\ and data\'
