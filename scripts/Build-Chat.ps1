param([switch]$Release)
$ErrorActionPreference = 'Stop'
$chatRoot = Split-Path -Parent $PSScriptRoot
# A prior Android build in the same shell leaves QA overrides in the process
# environment. Desktop builds must return to their own identifier/configuration.
if ($env:TAURI_ANDROID_PROJECT_PATH) {
    foreach ($chatAndroidVariable in @('TAURI_CONFIG', 'TAURI_ANDROID_PROJECT_PATH', 'TAURI_ANDROID_PACKAGE_UNESCAPED', 'WRY_ANDROID_PACKAGE', 'WRY_ANDROID_LIBRARY', 'WRY_ANDROID_KOTLIN_FILES_OUT_DIR')) {
        Remove-Item -LiteralPath ('Env:' + $chatAndroidVariable) -ErrorAction SilentlyContinue
    }
}
. (Join-Path $PSScriptRoot 'Enter-Dev.ps1')
$env:CARGO_HOME = Join-Path $chatRoot '.cache\cargo-home'
$env:LLAVA_UI_DATA_DIR = Join-Path $chatRoot '.cache\chat-data'
$env:CARGO_BUILD_JOBS = '4'
$env:TEMP = Join-Path $chatRoot '.cache\ui-tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
Push-Location (Join-Path $chatRoot 'apps\chat')
try {
    if (-not (Test-Path -LiteralPath 'node_modules')) { & npm.cmd ci; if ($LASTEXITCODE -ne 0) { throw 'npm ci failed' } }
    if ($Release) { & npm.cmd run tauri build -- --no-bundle } else { & npm.cmd run tauri build -- --debug --no-bundle }
    if ($LASTEXITCODE -ne 0) { throw 'Tauri build failed' }
    $chatProfile = if ($Release) { 'release' } else { 'debug' }
    $chatExecutable = Join-Path $env:CARGO_TARGET_DIR "$chatProfile\llava-chat.exe"
    $chatDelivery = Join-Path $chatRoot 'dist\chat-ui'
    New-Item -ItemType Directory -Force -Path $chatDelivery | Out-Null
    Copy-Item -LiteralPath $chatExecutable -Destination (Join-Path $chatDelivery 'llava-chat.exe') -Force
    Write-Host (Join-Path $chatDelivery 'llava-chat.exe')
} finally { Pop-Location }
