param([switch]$Browser)
$ErrorActionPreference = 'Stop'
$chatRoot = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot 'Enter-Dev.ps1')
$env:LLAVA_UI_DATA_DIR = Join-Path $chatRoot '.cache\chat-data'
$env:CARGO_BUILD_JOBS = '4'
$env:TEMP = Join-Path $chatRoot '.cache\ui-tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
Push-Location (Join-Path $chatRoot 'apps\chat')
try {
    if (-not (Test-Path -LiteralPath 'node_modules')) { & npm.cmd ci; if ($LASTEXITCODE -ne 0) { throw 'npm ci failed' } }
    if ($Browser) { & npm.cmd run dev } else { & npm.cmd run tauri dev }
    if ($LASTEXITCODE -ne 0) { throw 'Chat development command failed' }
} finally { Pop-Location }
