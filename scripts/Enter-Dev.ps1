# Dot-source this file: . .\scripts\Enter-Dev.ps1
$taskProjectRoot = Split-Path -Parent $PSScriptRoot
$taskLocalConfig = Join-Path $taskProjectRoot '.dev\local.json'
if (-not (Test-Path -LiteralPath $taskLocalConfig)) {
    throw "Missing local environment configuration: $taskLocalConfig"
}
$taskDevConfig = Get-Content -LiteralPath $taskLocalConfig -Raw | ConvertFrom-Json
$taskDevShell = Join-Path $taskDevConfig.visualStudio 'Common7\Tools\Launch-VsDevShell.ps1'
if (Test-Path -LiteralPath $taskDevShell) {
    & $taskDevShell -SkipAutomaticLocation -Arch amd64 -HostArch amd64
}
$env:ANDROID_HOME = $taskDevConfig.androidSdk
$env:ANDROID_SDK_ROOT = $taskDevConfig.androidSdk
$env:NDK_HOME = Join-Path $taskDevConfig.androidSdk ('ndk\' + $taskDevConfig.ndkVersion)
$env:ANDROID_NDK = $env:NDK_HOME
$env:ANDROID_NDK_HOME = $env:NDK_HOME
$env:JAVA_HOME = $taskDevConfig.javaHome
$env:LLAVA_ARTIFACTS = $taskDevConfig.artifactsRoot
$env:HF_HOME = Join-Path $taskDevConfig.artifactsRoot 'huggingface'
$env:PYTHONUTF8 = '1'
$env:UV_CACHE_DIR = Join-Path $taskProjectRoot '.cache\uv'
$env:npm_config_cache = Join-Path $taskProjectRoot '.cache\npm'
$env:CARGO_TARGET_DIR = Join-Path $taskProjectRoot '.cache\cargo-target'
$env:GRADLE_USER_HOME = Join-Path $taskProjectRoot '.cache\gradle'
$env:TORCH_HOME = Join-Path $taskProjectRoot '.cache\torch'
$env:TORCH_EXTENSIONS_DIR = Join-Path $taskProjectRoot '.cache\torch-extensions'
$env:TORCHINDUCTOR_CACHE_DIR = Join-Path $taskProjectRoot '.cache\torchinductor'
$env:MPLCONFIGDIR = Join-Path $taskProjectRoot '.cache\matplotlib'
$taskJavaSocketTemp = $taskDevConfig.javaSocketTemp
New-Item -ItemType Directory -Force -Path $taskJavaSocketTemp | Out-Null
# Keep Java's Unix-domain socket path outside MSIX-redirected AppData paths.
$taskSocketOption = "-Djdk.net.unixdomain.tmpdir=$taskJavaSocketTemp"
if ($env:JAVA_TOOL_OPTIONS -notlike '*-Djdk.net.unixdomain.tmpdir=*') {
    $env:JAVA_TOOL_OPTIONS = (($env:JAVA_TOOL_OPTIONS + ' ' + $taskSocketOption).Trim())
}
$taskPathEntries = @(
    (Join-Path $taskProjectRoot '.tools\tauri\node_modules\.bin'),
    (Join-Path $env:JAVA_HOME 'bin'),
    (Join-Path $env:ANDROID_HOME 'platform-tools'),
    (Join-Path $env:ANDROID_HOME 'cmdline-tools\latest\bin')
)
$env:PATH = ($taskPathEntries -join ';') + ';' + $env:PATH
. (Join-Path $taskProjectRoot '.venv\Scripts\Activate.ps1')
$env:FLATC_EXECUTABLE = Join-Path $taskProjectRoot '.venv\Scripts\flatc.exe'
Write-Host "Project environment: $taskProjectRoot"
Write-Host "Android SDK: $env:ANDROID_HOME"
Write-Host "Android NDK: $env:NDK_HOME"
