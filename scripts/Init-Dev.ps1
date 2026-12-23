#requires -Version 7.0
[CmdletBinding()]
param(
    [string]$AndroidSdk = $env:ANDROID_HOME,
    [string]$JavaHome = $env:JAVA_HOME,
    [string]$VisualStudio,
    [switch]$Standalone
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dev = Join-Path $root '.dev'
$config = Join-Path $dev 'local.json'
$workload = Join-Path $dev 'protected-workload.json'
if (-not $IsWindows) { throw 'The build and model supervisor require Windows.' }
if ($Standalone -and (Test-Path -LiteralPath $workload)) {
    $existing = Get-Content -LiteralPath $workload -Raw | ConvertFrom-Json -AsHashtable
    if ($existing.Count -ne 1 -or $existing.mode -cne 'standalone') {
        throw 'Existing workload monitoring configuration preserved. Omit -Standalone to use it.'
    }
}
if (-not (Test-Path -LiteralPath $config)) {
    if (-not $AndroidSdk) { $AndroidSdk = Join-Path $env:LOCALAPPDATA 'Android\Sdk' }
    if (-not $JavaHome) { throw 'Supply -JavaHome with the installation directory of JDK 21.' }
    if (-not $VisualStudio) {
        $finder = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
        if (Test-Path -LiteralPath $finder) {
            $VisualStudio = & $finder -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        }
    }
    if (-not $VisualStudio) { throw 'Install Visual Studio with Desktop development with C++, or supply -VisualStudio.' }
    $ndk = '28.2.13676358'
    foreach ($path in @(
        (Join-Path $VisualStudio 'Common7\Tools\Launch-VsDevShell.ps1'),
        (Join-Path $JavaHome 'bin\javac.exe'),
        (Join-Path $AndroidSdk 'platform-tools\adb.exe'),
        (Join-Path $AndroidSdk "ndk\$ndk\build\cmake\android.toolchain.cmake"),
        (Join-Path $root '.venv\Scripts\python.exe')
    )) {
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing prerequisite: $path" }
    }
    $settings = [ordered]@{
        androidSdk = (Resolve-Path -LiteralPath $AndroidSdk).Path
        ndkVersion = $ndk
        javaHome = (Resolve-Path -LiteralPath $JavaHome).Path
        visualStudio = (Resolve-Path -LiteralPath $VisualStudio).Path
        artifactsRoot = Join-Path $root '.cache\runtime\artifacts'
        javaSocketTemp = Join-Path $root '.cache\runtime\tmp'
    }
    New-Item -ItemType Directory -Force -Path $dev | Out-Null
    New-Item -ItemType File -Path $config -Value ($settings | ConvertTo-Json) | Out-Null
    Write-Host "Created $config"
} else {
    Write-Host "Keeping $config. Edit that file to change tool paths."
}
if ($Standalone -and -not (Test-Path -LiteralPath $workload)) {
    New-Item -ItemType File -Path $workload -Value '{"mode":"standalone"}' | Out-Null
    Write-Host 'Standalone mode selected. No external training job is monitored.'
}
