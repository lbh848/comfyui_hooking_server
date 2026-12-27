param([switch]$LauncherMode)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$OutputEncoding = [Console]::OutputEncoding
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8:backslashreplace'
$env:PYTHONNOUSERSITE = '1'
Remove-Item Env:PYTHONHOME, Env:PYTHONPATH, Env:VIRTUAL_ENV, Env:CONDA_PREFIX -ErrorAction SilentlyContinue
$sourceRoot = $PSScriptRoot
$workshopName = 'Comfy' + [char]0xACF5 + [char]0xBC29
$settingsUrl = 'http://127.0.0.1:28201/setting'
$uvVersion = '0.11.8'
$minimumUvVersion = [version]$uvVersion
$nodeVersion = '22.24.0'
$nodeSha256ByArch = @{
    'x64'   = '4263b6f719b291ceec663d4416100e745429f3981e76eb97d362409e635e3366'
    'arm64' = '05f458a6f16a9f035b1ee8e007416892b081fc3e3ce89f8f60feba99a8efae61'
}
$mutex = New-Object System.Threading.Mutex($false, 'Local\ComfyWorkshopSettingsLauncher28201')
$ownsMutex = $false
$exitCode = 0

function Write-StartupStatus([string]$Stage, [string]$Message) {
    if ($LauncherMode) { Write-Output "COMFY_STARTUP|$Stage|$Message" }
    else { Write-Host $Message }
}

function Add-PathDirectory([string]$Directory, [switch]$Prepend) {
    if ([string]::IsNullOrWhiteSpace($Directory) -or -not (Test-Path -LiteralPath $Directory -PathType Container)) {
        return
    }
    $normalized = $Directory.TrimEnd('\')
    $entries = @($env:PATH -split ';' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    $filtered = @($entries | Where-Object { $_.TrimEnd('\') -ine $normalized })
    if ($Prepend) {
        $env:PATH = (@($normalized) + $filtered) -join ';'
    } elseif ($filtered.Count -eq $entries.Count) {
        $env:PATH = ($entries + @($normalized)) -join ';'
    }
}

function Add-StandardToolPaths {
    if (-not (Get-Command git.exe -ErrorAction SilentlyContinue)) {
        $gitDirs = New-Object System.Collections.Generic.List[string]
        if ($env:LOCALAPPDATA) { $gitDirs.Add((Join-Path $env:LOCALAPPDATA 'Programs\Git\cmd')) }
        if ($env:ProgramFiles) { $gitDirs.Add((Join-Path $env:ProgramFiles 'Git\cmd')) }
        if ($env:ProgramW6432) { $gitDirs.Add((Join-Path $env:ProgramW6432 'Git\cmd')) }
        foreach ($dir in $gitDirs) {
            if (Test-Path -LiteralPath (Join-Path $dir 'git.exe') -PathType Leaf) {
                Add-PathDirectory $dir
                break
            }
        }
    }
}

function Test-UvCandidate([string]$Executable) {
    if ([string]::IsNullOrWhiteSpace($Executable) -or -not (Test-Path -LiteralPath $Executable -PathType Leaf)) {
        return $false
    }
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $output = (& $Executable --version 2>$null | Out-String)
        if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($output)) {
            return $false
        }
        if ($output -match '\buv\s+(\d+)\.(\d+)\.(\d+)\b') {
            return ([version]"$($Matches[1]).$($Matches[2]).$($Matches[3])") -ge $minimumUvVersion
        }
        return $false
    } catch {
        return $false
    } finally {
        $ErrorActionPreference = $previous
    }
}

function Find-UsableUv {
    $candidates = New-Object System.Collections.Generic.List[string]
    $candidates.Add((Join-Path $sourceRoot ".tools\uv-$uvVersion\uv.exe"))
    $toolsDir = Join-Path $sourceRoot '.tools'
    if (Test-Path -LiteralPath $toolsDir -PathType Container) {
        $localTools = @(Get-ChildItem -LiteralPath $toolsDir -Directory -Filter 'uv-*' -ErrorAction SilentlyContinue | Sort-Object Name -Descending)
        foreach ($tool in $localTools) {
            $candidates.Add((Join-Path $tool.FullName 'uv.exe'))
        }
    }
    $command = Get-Command uv.exe -ErrorAction SilentlyContinue
    if ($command -and $command.Source) {
        $candidates.Add($command.Source)
    }
    if ($env:USERPROFILE) {
        $candidates.Add((Join-Path $env:USERPROFILE '.local\bin\uv.exe'))
    }
    if ($env:LOCALAPPDATA) {
        $candidates.Add((Join-Path $env:LOCALAPPDATA 'Programs\uv\uv.exe'))
    }
    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
    foreach ($candidate in $candidates) {
        if ([string]::IsNullOrWhiteSpace($candidate) -or -not $seen.Add($candidate)) {
            continue
        }
        if (Test-UvCandidate $candidate) {
            Add-PathDirectory (Split-Path -Parent $candidate) -Prepend
            return $candidate
        }
    }
    return $null
}

function Install-ProjectUv {
    $uvToolDir = Join-Path $sourceRoot ".tools\uv-$uvVersion"
    $localUv = Join-Path $uvToolDir 'uv.exe'
    Write-StartupStatus 'runtime' "Installing project-local uv $uvVersion."
    $powershell = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
    $installCommand = "[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12; irm 'https://astral.sh/uv/$uvVersion/install.ps1' | iex"
    $prevInstallDir = $env:UV_INSTALL_DIR
    $prevNoModify = $env:UV_NO_MODIFY_PATH
    try {
        $env:UV_INSTALL_DIR = $uvToolDir
        $env:UV_NO_MODIFY_PATH = '1'
        & $powershell -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -Command $installCommand
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to install project-local uv $uvVersion. Check the network connection and try again."
        }
    } finally {
        if ($null -eq $prevInstallDir) { Remove-Item Env:UV_INSTALL_DIR -ErrorAction SilentlyContinue }
        else { $env:UV_INSTALL_DIR = $prevInstallDir }
        if ($null -eq $prevNoModify) { Remove-Item Env:UV_NO_MODIFY_PATH -ErrorAction SilentlyContinue }
        else { $env:UV_NO_MODIFY_PATH = $prevNoModify }
    }
    if (-not (Test-UvCandidate $localUv)) {
        throw "uv installer completed, but a usable uv.exe was not found at $localUv."
    }
    Add-PathDirectory $uvToolDir -Prepend
    return $localUv
}

function Get-NodeArch {
    $rawArch = if (-not [string]::IsNullOrWhiteSpace($env:PROCESSOR_ARCHITEW6432)) {
        $env:PROCESSOR_ARCHITEW6432
    } else {
        $env:PROCESSOR_ARCHITECTURE
    }
    switch ($rawArch) {
        'AMD64' { return 'x64' }
        'ARM64' { return 'arm64' }
        default {
            throw "Unsupported Windows architecture for automatic Node.js installation: $rawArch. Install Node.js 22 LTS and try again."
        }
    }
}

function Get-FileSha256([string]$FilePath) {
    $sha256 = [System.Security.Cryptography.SHA256]::Create()
    $stream = [System.IO.File]::OpenRead($FilePath)
    try {
        return ([System.BitConverter]::ToString($sha256.ComputeHash($stream))).Replace('-', '').ToLowerInvariant()
    } finally {
        $stream.Dispose()
        $sha256.Dispose()
    }
}

function Test-NodeCandidate([string]$NodeExe) {
    if ([string]::IsNullOrWhiteSpace($NodeExe) -or -not (Test-Path -LiteralPath $NodeExe -PathType Leaf)) {
        return $false
    }
    $npmCmd = Join-Path (Split-Path -Parent $NodeExe) 'npm.cmd'
    if (-not (Test-Path -LiteralPath $npmCmd -PathType Leaf)) {
        return $false
    }
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $output = (& $NodeExe --version 2>$null | Out-String)
        if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($output)) {
            return $false
        }
        if ($output.Trim() -match '^v(\d+)\.(\d+)\.(\d+)\b') {
            $ver = [version]"$($Matches[1]).$($Matches[2]).$($Matches[3])"
            return ($ver.Major -eq 20 -or $ver.Major -ge 22)
        }
        return $false
    } catch {
        return $false
    } finally {
        $ErrorActionPreference = $previous
    }
}

function Find-UsableNode([string]$NodeArch) {
    $candidates = New-Object System.Collections.Generic.List[string]
    $candidates.Add((Join-Path $sourceRoot ".tools\node-v$nodeVersion-win-$NodeArch\node.exe"))
    $toolsDir = Join-Path $sourceRoot '.tools'
    if (Test-Path -LiteralPath $toolsDir -PathType Container) {
        $localTools = @(Get-ChildItem -LiteralPath $toolsDir -Directory -Filter 'node-*' -ErrorAction SilentlyContinue | Sort-Object Name -Descending)
        foreach ($tool in $localTools) {
            $candidates.Add((Join-Path $tool.FullName 'node.exe'))
        }
    }
    $command = Get-Command node.exe -ErrorAction SilentlyContinue
    if ($command -and $command.Source) {
        $candidates.Add($command.Source)
    }
    if ($env:ProgramFiles) { $candidates.Add((Join-Path $env:ProgramFiles 'nodejs\node.exe')) }
    if ($env:ProgramW6432) { $candidates.Add((Join-Path $env:ProgramW6432 'nodejs\node.exe')) }
    if ($env:LOCALAPPDATA) { $candidates.Add((Join-Path $env:LOCALAPPDATA 'Programs\nodejs\node.exe')) }
    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
    foreach ($candidate in $candidates) {
        if ([string]::IsNullOrWhiteSpace($candidate) -or -not $seen.Add($candidate)) {
            continue
        }
        if (Test-NodeCandidate $candidate) {
            $nodeDir = Split-Path -Parent $candidate
            Add-PathDirectory $nodeDir -Prepend
            return (Join-Path $nodeDir 'npm.cmd')
        }
    }
    return $null
}

function Install-ProjectNode([string]$NodeArch) {
    if (-not $nodeSha256ByArch.ContainsKey($NodeArch)) {
        throw "Unsupported Windows architecture for automatic Node.js installation: $NodeArch. Install Node.js 22 LTS and try again."
    }
    $expectedHash = $nodeSha256ByArch[$NodeArch]
    $toolsDir = Join-Path $sourceRoot '.tools'
    $nodeToolDir = Join-Path $toolsDir "node-v$nodeVersion-win-$NodeArch"
    $localNode = Join-Path $nodeToolDir 'node.exe'
    $localNpm = Join-Path $nodeToolDir 'npm.cmd'
    $archiveName = "node-v$nodeVersion-win-$NodeArch.zip"
    $downloadUrl = "https://nodejs.org/dist/v$nodeVersion/$archiveName"
    $zipPath = Join-Path $toolsDir ".node-dl-$PID.zip"
    $stageDir = Join-Path $toolsDir ".node-tmp-$PID"
    Write-StartupStatus 'ui-dependencies' "Installing project-local Node.js $nodeVersion."
    if (-not (Test-Path -LiteralPath $toolsDir -PathType Container)) {
        New-Item -ItemType Directory -Path $toolsDir -Force | Out-Null
    }
    Get-ChildItem -LiteralPath $toolsDir -Filter '.node-dl-*.zip' -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
    Get-ChildItem -LiteralPath $toolsDir -Directory -Filter '.node-tmp-*' -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        $webClient = New-Object System.Net.WebClient
        try {
            $webClient.DownloadFile($downloadUrl, $zipPath)
        } catch {
            throw "Failed to download project-local Node.js $nodeVersion. Check the network connection and try again."
        } finally {
            $webClient.Dispose()
        }
        $actualHash = Get-FileSha256 $zipPath
        if ($actualHash -ine $expectedHash) {
            throw "Downloaded Node.js $nodeVersion archive failed SHA-256 verification."
        }
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        [System.IO.Compression.ZipFile]::ExtractToDirectory($zipPath, $stageDir)
        $extractedDir = Join-Path $stageDir "node-v$nodeVersion-win-$NodeArch"
        if (-not (Test-NodeCandidate (Join-Path $extractedDir 'node.exe'))) {
            throw "Node.js archive extracted, but a usable node.exe/npm.cmd was not found."
        }
        if (Test-Path -LiteralPath $nodeToolDir) {
            Remove-Item -LiteralPath $nodeToolDir -Recurse -Force
        }
        [System.IO.Directory]::Move($extractedDir, $nodeToolDir)
    } finally {
        if (Test-Path -LiteralPath $zipPath) { Remove-Item -LiteralPath $zipPath -Force -ErrorAction SilentlyContinue }
        if (Test-Path -LiteralPath $stageDir) { Remove-Item -LiteralPath $stageDir -Recurse -Force -ErrorAction SilentlyContinue }
    }
    if (-not (Test-NodeCandidate $localNode)) {
        throw "Project-local Node.js $nodeVersion verification failed at $localNode."
    }
    Add-PathDirectory $nodeToolDir -Prepend
    return $localNpm
}

function Get-PythonEnvStamp([string]$Root) {
    $pyproject = Join-Path $Root 'pyproject.toml'
    if (-not (Test-Path -LiteralPath $pyproject -PathType Leaf)) {
        return $null
    }
    $parts = New-Object System.Collections.Generic.List[string]
    foreach ($name in @('pyproject.toml', 'uv.lock', '.python-version')) {
        $filePath = Join-Path $Root $name
        if (Test-Path -LiteralPath $filePath -PathType Leaf) {
            $hash = Get-FileSha256 $filePath
            $parts.Add("$name=$hash")
        }
    }
    return ($parts -join ';')
}

function Get-UiInputFiles([string]$SourceRoot, [string]$UiRoot) {
    $normalizedSourceRoot = [System.IO.Path]::GetFullPath($SourceRoot).TrimEnd('\') + '\'
    $filesByPath = New-Object 'System.Collections.Generic.Dictionary[string, System.IO.FileInfo]' ([System.StringComparer]::OrdinalIgnoreCase)

    $addFileIfInside = {
        param([string]$CandidatePath)
        if ([string]::IsNullOrWhiteSpace($CandidatePath)) { return }
        try {
            $fullPath = [System.IO.Path]::GetFullPath($CandidatePath)
        } catch {
            return
        }
        if (-not $fullPath.StartsWith($normalizedSourceRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
            return
        }
        if (-not $filesByPath.ContainsKey($fullPath) -and (Test-Path -LiteralPath $fullPath -PathType Leaf)) {
            $filesByPath[$fullPath] = Get-Item -LiteralPath $fullPath
        }
    }

    $uiSrcDir = Join-Path $UiRoot 'src'
    $uiSrcFiles = New-Object System.Collections.Generic.List[System.IO.FileInfo]
    if (Test-Path -LiteralPath $uiSrcDir -PathType Container) {
        foreach ($item in @(Get-ChildItem -LiteralPath $uiSrcDir -Recurse -File)) {
            $uiSrcFiles.Add($item)
            & $addFileIfInside $item.FullName
        }
    }

    $uiPublicDir = Join-Path $UiRoot 'public'
    if (Test-Path -LiteralPath $uiPublicDir -PathType Container) {
        foreach ($item in @(Get-ChildItem -LiteralPath $uiPublicDir -Recurse -File)) {
            & $addFileIfInside $item.FullName
        }
    }

    $uiRootExtensions = @('.json', '.ts', '.html', '.js', '.cjs', '.mjs', '.css')
    if (Test-Path -LiteralPath $UiRoot -PathType Container) {
        foreach ($item in @(Get-ChildItem -LiteralPath $UiRoot -File | Where-Object { $uiRootExtensions -contains $_.Extension.ToLowerInvariant() })) {
            & $addFileIfInside $item.FullName
        }
    }

    $sharedStaticDir = Join-Path $SourceRoot 'frontend\static'
    $sharedStaticExtensions = @('.js', '.ts', '.json', '.css')
    if (Test-Path -LiteralPath $sharedStaticDir -PathType Container) {
        foreach ($item in @(Get-ChildItem -LiteralPath $sharedStaticDir -File | Where-Object { $sharedStaticExtensions -contains $_.Extension.ToLowerInvariant() })) {
            & $addFileIfInside $item.FullName
        }
    }

    foreach ($extraName in @('llm_sp.json', 'llm_routing_catalog.json')) {
        & $addFileIfInside (Join-Path $SourceRoot $extraName)
    }

    $scanExtensions = @('.ts', '.tsx', '.js', '.jsx', '.css')
    $importPattern = '[''"]((?:\.\./){2,}[^''"\r\n]+)[''"]'
    $fallbackSuffixes = @('.ts', '.tsx', '.d.ts', '.js', '.jsx', '.json', '.css')
    foreach ($srcFile in $uiSrcFiles) {
        if ($scanExtensions -notcontains $srcFile.Extension.ToLowerInvariant()) {
            continue
        }
        $content = [System.IO.File]::ReadAllText($srcFile.FullName)
        foreach ($match in [regex]::Matches($content, $importPattern)) {
            $cleanSpecifier = ($match.Groups[1].Value -split '[?#]', 2)[0]
            if ([string]::IsNullOrWhiteSpace($cleanSpecifier)) { continue }
            try {
                $candidateBase = [System.IO.Path]::GetFullPath((Join-Path $srcFile.DirectoryName $cleanSpecifier))
            } catch {
                continue
            }
            if (-not $candidateBase.StartsWith($normalizedSourceRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
                continue
            }
            & $addFileIfInside $candidateBase
            if ($candidateBase.EndsWith('.js', [System.StringComparison]::OrdinalIgnoreCase)) {
                $stem = $candidateBase.Substring(0, $candidateBase.Length - 3)
                & $addFileIfInside ($stem + '.d.ts')
                & $addFileIfInside ($stem + '.ts')
            } elseif (-not [System.IO.Path]::HasExtension($candidateBase)) {
                foreach ($suffix in $fallbackSuffixes) {
                    & $addFileIfInside ($candidateBase + $suffix)
                }
            }
        }
    }

    $byRelative = New-Object 'System.Collections.Generic.Dictionary[string, System.IO.FileInfo]' ([System.StringComparer]::Ordinal)
    foreach ($entry in $filesByPath.Values) {
        $relativePath = $entry.FullName.Substring($normalizedSourceRoot.Length).Replace('\', '/')
        $byRelative[$relativePath] = $entry
    }
    $sortedKeys = New-Object string[] $byRelative.Count
    $byRelative.Keys.CopyTo($sortedKeys, 0)
    [System.Array]::Sort($sortedKeys, [System.StringComparer]::Ordinal)

    $result = New-Object System.Collections.Generic.List[System.IO.FileInfo]
    foreach ($key in $sortedKeys) {
        $result.Add($byRelative[$key])
    }
    return $result.ToArray()
}

function Get-UiBuildStamp([string]$SourceRoot, [object[]]$InputFiles) {
    $normalizedSourceRoot = [System.IO.Path]::GetFullPath($SourceRoot).TrimEnd('\') + '\'
    $sha256 = [System.Security.Cryptography.SHA256]::Create()
    try {
        $lines = New-Object System.Collections.Generic.List[string]
        foreach ($file in $InputFiles) {
            if ($null -eq $file) { continue }
            $relativePath = $file.FullName.Substring($normalizedSourceRoot.Length).Replace('\', '/')
            $stream = [System.IO.File]::OpenRead($file.FullName)
            try {
                $fileHash = ([System.BitConverter]::ToString($sha256.ComputeHash($stream))).Replace('-', '').ToLowerInvariant()
            } finally {
                $stream.Dispose()
            }
            $lines.Add("$relativePath=$fileHash")
        }
        $manifestText = "v1`n" + ($lines -join "`n")
        $manifestBytes = [System.Text.Encoding]::UTF8.GetBytes($manifestText)
        $manifestHash = ([System.BitConverter]::ToString($sha256.ComputeHash($manifestBytes))).Replace('-', '').ToLowerInvariant()
        return "v1:$manifestHash"
    } finally {
        $sha256.Dispose()
    }
}

function Get-UiDepsStamp([string]$LockFile, [string]$NodeArch) {
    if (-not (Test-Path -LiteralPath $LockFile -PathType Leaf)) {
        return $null
    }
    return "v1:${NodeArch}:$(Get-FileSha256 $LockFile)"
}

function Test-VenvPython([string]$PythonPath, [bool]$CheckPackages) {
    if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) {
        return $false
    }
    $checkCode = if ($CheckPackages) {
        'import sys, aiohttp; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)'
    } else {
        'import sys; raise SystemExit(0)'
    }
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $PythonPath -c $checkCode 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    } finally {
        $ErrorActionPreference = $previous
    }
}

function Open-RunningSettings {
    try {
        $status = Invoke-RestMethod 'http://127.0.0.1:28201/api/setting/status' -TimeoutSec 2
    } catch {
        return $false
    }
    if ($status.name -ne $workshopName -or $status.mode -ne 'settings') {
        throw 'Port 28201 is used by another application. Close it and try again.'
    }
    if ($LauncherMode) { Write-StartupStatus 'ready' 'Connecting to the running workspace.' | Out-Host }
    else { Start-Process $settingsUrl }
    return $true
}

try {
    Set-Location -LiteralPath $sourceRoot
    if (-not $LauncherMode) { $Host.UI.RawUI.WindowTitle = 'Comfy Workshop' }
    Write-StartupStatus 'checking' 'Checking the startup environment.'
    if (Open-RunningSettings) { exit 0 }
    try {
        $ownsMutex = $mutex.WaitOne(0)
    } catch [System.Threading.AbandonedMutexException] {
        $ownsMutex = $true
    }
    if (-not $ownsMutex) {
        Write-StartupStatus 'waiting' 'Another launcher is preparing the workspace. Please wait.'
        exit 0
    }

    $client = New-Object Net.Sockets.TcpClient
    try {
        $portInUse = $client.ConnectAsync('127.0.0.1', 28201).Wait(500)
    } catch {
        $portInUse = $false
    } finally {
        $client.Dispose()
    }
    if ($portInUse) {
        throw 'Port 28201 is busy, but Comfy Workshop is unavailable. Check the running application.'
    }

    Add-StandardToolPaths
    $uv = Find-UsableUv
    $python = Join-Path $sourceRoot '.venv\Scripts\python.exe'
    $stampFile = Join-Path $sourceRoot '.venv\.comfy-sync-stamp'
    $expectedStamp = Get-PythonEnvStamp $sourceRoot

    $pythonExists = Test-Path -LiteralPath $python -PathType Leaf
    $pythonHealthy = $false
    if ($pythonExists) {
        $pythonHealthy = Test-VenvPython $python ([bool]$expectedStamp)
    }
    $stampMatches = $true
    if ($expectedStamp) {
        $savedStamp = ''
        if (Test-Path -LiteralPath $stampFile -PathType Leaf) {
            $rawStamp = Get-Content -LiteralPath $stampFile -Raw -ErrorAction SilentlyContinue
            if ($null -ne $rawStamp) { $savedStamp = $rawStamp.Trim() }
        }
        $stampMatches = ($savedStamp -eq $expectedStamp)
    }

    if (-not $pythonHealthy -or -not $stampMatches) {
        if ($pythonExists) {
            Write-StartupStatus 'runtime' 'Updating the Python environment.'
        } else {
            Write-StartupStatus 'runtime' 'Preparing the Python environment for the first launch.'
        }
        if (-not $uv) {
            $uv = Install-ProjectUv
        }
        $syncArgs = @('sync')
        if (Test-Path -LiteralPath (Join-Path $sourceRoot 'uv.lock') -PathType Leaf) {
            $syncArgs += '--frozen'
        }
        & $uv @syncArgs
        if ($LASTEXITCODE -ne 0) { throw 'Python environment setup failed. See the log above.' }
        if (-not (Test-VenvPython $python ([bool]$expectedStamp))) {
            Write-StartupStatus 'runtime' 'Repairing the Python environment.'
            & $uv @syncArgs --reinstall
            if ($LASTEXITCODE -ne 0 -or -not (Test-VenvPython $python ([bool]$expectedStamp))) {
                throw 'Python environment verification failed after setup. See the log above.'
            }
        }
        if ($expectedStamp) {
            $syncedStamp = Get-PythonEnvStamp $sourceRoot
            if ($syncedStamp) {
                [System.IO.File]::WriteAllText($stampFile, $syncedStamp, [System.Text.Encoding]::ASCII)
            }
        }
    }

    Write-StartupStatus 'ui' 'Preparing the workspace UI.'
    $uiRoot = Join-Path $sourceRoot 'settings_ui'
    $uiPackageJson = Join-Path $uiRoot 'package.json'
    $uiLockFile = Join-Path $uiRoot 'package-lock.json'
    $index = Join-Path $uiRoot 'dist\index.html'
    $uiAssetsDir = Join-Path $uiRoot 'dist\assets'
    $uiStampFile = Join-Path $uiRoot 'dist\.comfy-ui-stamp'
    $hasUiProject = Test-Path -LiteralPath $uiPackageJson -PathType Leaf
    $uiInputFiles = @()
    $expectedUiStamp = $null
    if ($hasUiProject) {
        $uiInputFiles = @(Get-UiInputFiles $sourceRoot $uiRoot)
        $expectedUiStamp = Get-UiBuildStamp $sourceRoot $uiInputFiles
    }
    $buildNeeded = -not (Test-Path -LiteralPath $index -PathType Leaf)
    if (-not $buildNeeded -and $hasUiProject) {
        if (-not (Test-Path -LiteralPath $uiAssetsDir -PathType Container)) {
            $buildNeeded = $true
        } elseif (Test-Path -LiteralPath $uiStampFile -PathType Leaf) {
            $savedUiStamp = ''
            $rawUiStamp = Get-Content -LiteralPath $uiStampFile -Raw -ErrorAction SilentlyContinue
            if ($null -ne $rawUiStamp) { $savedUiStamp = $rawUiStamp.Trim() }
            $buildNeeded = ($savedUiStamp -ne $expectedUiStamp)
        } else {
            $builtAt = (Get-Item -LiteralPath $index).LastWriteTimeUtc
            $buildNeeded = @($uiInputFiles | Where-Object { $_.LastWriteTimeUtc -gt $builtAt }).Count -gt 0
            if (-not $buildNeeded -and $expectedUiStamp) {
                [System.IO.File]::WriteAllText($uiStampFile, $expectedUiStamp, [System.Text.Encoding]::ASCII)
            }
        }
    }
    if ($buildNeeded) {
        if (-not $hasUiProject) {
            throw 'Workspace UI build is required, but settings_ui/package.json was not found.'
        }
        $nodeArch = Get-NodeArch
        $npmCmd = Find-UsableNode $nodeArch
        if (-not $npmCmd) {
            $npmCmd = Install-ProjectNode $nodeArch
        }
        Push-Location -LiteralPath $uiRoot
        $prevUpdateNotifier = $env:npm_config_update_notifier
        try {
            $env:npm_config_update_notifier = 'false'
            $installedLock = Join-Path $uiRoot 'node_modules\.package-lock.json'
            $depsStampFile = Join-Path $uiRoot 'node_modules\.comfy-ui-deps-stamp'
            $tscBin = Join-Path $uiRoot 'node_modules\.bin\tsc.cmd'
            $viteBin = Join-Path $uiRoot 'node_modules\.bin\vite.cmd'
            $expectedDepsStamp = Get-UiDepsStamp $uiLockFile $nodeArch
            $depsNeeded = -not (Test-Path -LiteralPath $installedLock -PathType Leaf) -or
                -not (Test-Path -LiteralPath $tscBin -PathType Leaf) -or
                -not (Test-Path -LiteralPath $viteBin -PathType Leaf)
            if (-not $depsNeeded -and $expectedDepsStamp) {
                if (Test-Path -LiteralPath $depsStampFile -PathType Leaf) {
                    $savedDepsStamp = ''
                    $rawDepsStamp = Get-Content -LiteralPath $depsStampFile -Raw -ErrorAction SilentlyContinue
                    if ($null -ne $rawDepsStamp) { $savedDepsStamp = $rawDepsStamp.Trim() }
                    $depsNeeded = ($savedDepsStamp -ne $expectedDepsStamp)
                } else {
                    $depsNeeded = (Get-Item -LiteralPath $uiLockFile).LastWriteTimeUtc -gt (Get-Item -LiteralPath $installedLock).LastWriteTimeUtc
                    if (-not $depsNeeded) {
                        [System.IO.File]::WriteAllText($depsStampFile, $expectedDepsStamp, [System.Text.Encoding]::ASCII)
                    }
                }
            }
            if ($depsNeeded) {
                Write-StartupStatus 'ui-dependencies' 'Installing UI dependencies.'
                if ($expectedDepsStamp) {
                    & $npmCmd ci --no-audit --no-fund
                } else {
                    & $npmCmd install --no-audit --no-fund
                }
                if ($LASTEXITCODE -ne 0) { throw 'UI dependency installation failed. See the log above.' }
                if ($expectedDepsStamp -and (Test-Path -LiteralPath (Join-Path $uiRoot 'node_modules') -PathType Container)) {
                    [System.IO.File]::WriteAllText($depsStampFile, $expectedDepsStamp, [System.Text.Encoding]::ASCII)
                }
            }
            Write-StartupStatus 'ui-build' 'Building the updated workspace UI.'
            & $npmCmd run build
            if ($LASTEXITCODE -ne 0) { throw 'UI build failed. See the log above.' }
            if (-not (Test-Path -LiteralPath $index -PathType Leaf) -or -not (Test-Path -LiteralPath $uiAssetsDir -PathType Container)) {
                throw 'UI build completed, but expected dist output files were not found.'
            }
            if ($expectedUiStamp) {
                [System.IO.File]::WriteAllText($uiStampFile, $expectedUiStamp, [System.Text.Encoding]::ASCII)
            }
        } finally {
            if ($null -eq $prevUpdateNotifier) { Remove-Item Env:npm_config_update_notifier -ErrorAction SilentlyContinue }
            else { $env:npm_config_update_notifier = $prevUpdateNotifier }
            Pop-Location
        }
    }

    Write-Host ''
    Write-StartupStatus 'server' 'Connecting to the workspace server.'
    Write-Host "URL: $settingsUrl"
    if (-not $LauncherMode) { Write-Host 'Keep this window open while using the workspace. Use the shutdown button or Ctrl+C to stop.' }
    Write-Host ''
    if ($LauncherMode) { & $python -u (Join-Path $sourceRoot 'settings_server.py') --no-browser }
    else { & $python -u (Join-Path $sourceRoot 'settings_server.py') }
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) { throw "Comfy Workshop exited with code $exitCode. See the log above." }
} catch {
    Write-Host "`n[ERROR] $($_.Exception.Message)" -ForegroundColor Red
    if ($LauncherMode) { Write-StartupStatus 'error' $_.Exception.Message }
    else { Read-Host 'Press Enter to close' | Out-Null }
    $exitCode = 1
} finally {
    if ($ownsMutex) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
exit $exitCode
