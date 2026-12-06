# QwenUp: one command to install and start, on Windows.
#
#   .\install.ps1                 install (the first time) or start (afterwards)
#   .\install.ps1 --reconfigure   change the setup
#   .\install.ps1 --help          all options
#
# Without a copy of the app next to it (for example run with irm | iex), it downloads the
# app into %USERPROFILE%\QwenUp first, from the latest release. Set QWENUP_DIR or QWENUP_REPO to change that.
$ErrorActionPreference = 'Stop'
$Repo = if ($env:QWENUP_REPO) { $env:QWENUP_REPO } elseif ($env:QWEN4_MOD_REPO) { $env:QWEN4_MOD_REPO } else { 'https://github.com/idark7/qwenup.git' }
$Dest = if ($env:QWENUP_DIR) { $env:QWENUP_DIR } elseif ($env:QWEN4_MOD_DIR) { $env:QWEN4_MOD_DIR } else { Join-Path $HOME 'QwenUp' }

function Ask-Yes([string]$Question) {
    $answer = Read-Host "$Question [Y/n]"
    return -not ($answer -match '^[nN]')
}

# 1. Find the app folder, or download the app.
$App = $null
if ($PSScriptRoot -and (Test-Path (Join-Path $PSScriptRoot 'installer.py'))) {
    $App = $PSScriptRoot
} elseif (Test-Path (Join-Path $Dest 'installer.py')) {
    $App = $Dest
    if ((Get-Command git -ErrorAction SilentlyContinue) -and (Test-Path (Join-Path $Dest '.git'))) {
        git -C $Dest pull --ff-only --quiet 2>$null
        if ($LASTEXITCODE -ne 0) { Write-Host "Could not update $Dest. Using the copy you have." }
    }
} else {
    Write-Host "Downloading QwenUp into $Dest..."
    # The latest release first (each download is counted on the release page), then the main branch.
    $base = $Repo -replace '\.git$', ''
    $zip = Join-Path ([IO.Path]::GetTempPath()) 'qwenup.zip'
    $unpacked = Join-Path ([IO.Path]::GetTempPath()) 'qwenup-unpacked'
    $done = $false
    foreach ($archive in @("$base/releases/latest/download/qwenup.zip", "$base/archive/refs/heads/main.zip")) {
        try {
            Invoke-WebRequest -UseBasicParsing -Uri $archive -OutFile $zip
            if (Test-Path $unpacked) { Remove-Item -Recurse -Force $unpacked }
            Expand-Archive -Path $zip -DestinationPath $unpacked
            $inner = Get-ChildItem $unpacked -Directory | Select-Object -First 1
            New-Item -ItemType Directory -Force -Path $Dest | Out-Null
            Get-ChildItem $inner.FullName -Force | Move-Item -Destination $Dest
            $done = $true
            break
        } catch {
            continue
        } finally {
            Remove-Item -Force $zip -ErrorAction SilentlyContinue
            Remove-Item -Recurse -Force $unpacked -ErrorAction SilentlyContinue
        }
    }
    if (-not $done -or -not (Test-Path (Join-Path $Dest 'installer.py'))) {
        Write-Host "Could not download QwenUp from $base."
        exit 1
    }
    $App = $Dest
}
Set-Location $App

# 2. Find Python 3.10 or later, and offer to install it if there is none.
function Find-Python {
    $candidates = @(@('py', '-3'), @('python'), @('python3'))
    foreach ($candidate in $candidates) {
        $exe = $candidate[0]
        $rest = @($candidate | Select-Object -Skip 1)
        if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
        try {
            & $exe @rest -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>$null
            if ($LASTEXITCODE -eq 0) { return , $candidate }
        } catch { }
    }
    return $null
}

$Python = Find-Python
if (-not $Python) {
    if ((Get-Command winget -ErrorAction SilentlyContinue) -and (Ask-Yes 'Python 3.10+ is needed. Install Python 3.12 with winget?')) {
        winget install --exact --id Python.Python.3.12 --scope user
        $env:Path = [Environment]::GetEnvironmentVariable('Path', 'User') + ';' + [Environment]::GetEnvironmentVariable('Path', 'Machine')
        $Python = Find-Python
    }
    if (-not $Python) {
        Write-Host 'Python 3.10 or later is needed. Install it from https://www.python.org/downloads/windows/ (tick "Add python.exe to PATH"), then run this again.'
        Start-Process 'https://www.python.org/downloads/windows/'
        exit 1
    }
}

# 3. Hand over to the installer.
$exe = $Python[0]
$rest = @($Python | Select-Object -Skip 1)
& $exe @rest (Join-Path $App 'installer.py') @args
exit $LASTEXITCODE
