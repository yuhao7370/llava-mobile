#requires -Version 7.0
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$ApkPath,
    [string]$NativeLibraryPath,
    [string]$RuntimeLibraryDirectory,
    [string]$ReportPath
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$qaVerifyRoot = [IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
$qaLocal = Get-Content -LiteralPath (Join-Path $qaVerifyRoot '.dev\local.json') -Raw | ConvertFrom-Json
$qaBase = Get-Content -LiteralPath (Join-Path $qaVerifyRoot 'apps\chat\src-tauri\tauri.conf.json') -Raw | ConvertFrom-Json
$qaAndroid = Get-Content -LiteralPath (Join-Path $qaVerifyRoot 'apps\chat\src-tauri\tauri.android.conf.json') -Raw | ConvertFrom-Json -AsHashtable
$qaExpectedVersion = if ($qaAndroid.Contains('version')) { $qaAndroid.version } else { $qaBase.version }
$qaSemanticVersion = [version]$qaExpectedVersion
$qaExpectedCode = $qaSemanticVersion.Major * 1000000 + $qaSemanticVersion.Minor * 1000 + [Math]::Max(0, $qaSemanticVersion.Build)
if ($qaAndroid.bundle.android.Contains('versionCode')) { $qaExpectedCode = [int]$qaAndroid.bundle.android.versionCode }
$ApkPath = (Resolve-Path -LiteralPath $ApkPath).Path
$qaTools = Get-ChildItem -LiteralPath (Join-Path $qaLocal.androidSdk 'build-tools') -Directory |
    Where-Object { $_.Name -match '^\d+\.\d+\.\d+$' } | Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1
$qaJava = Join-Path $qaLocal.javaHome 'bin\java.exe'
$qaReadElf = Join-Path $qaLocal.androidSdk ('ndk\' + $qaLocal.ndkVersion + '\toolchains\llvm\prebuilt\windows-x86_64\bin\llvm-readelf.exe')
$qaVerifyTemp = Join-Path $qaVerifyRoot ('.cache\android-qa\verify-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $qaVerifyTemp | Out-Null
if (-not $ReportPath) { $ReportPath = $ApkPath + '.verification.json' }

$qaSignatureOutput = & $qaJava '-Xmx512m' '-jar' (Join-Path $qaTools.FullName 'lib\apksigner.jar') verify --verbose --print-certs $ApkPath 2>&1
if ($LASTEXITCODE -ne 0) { throw ('APK signature verification failed: ' + ($qaSignatureOutput -join "`n")) }
$qaSignatureText = $qaSignatureOutput -join "`n"
$qaSignerMatches = [regex]::Matches($qaSignatureText, '(?m)^(?:Signer #\d+|V\d(?:\.\d+)? Signer):? certificate SHA-256 digest:\s*([0-9a-fA-F]+)')
if ($qaSignerMatches.Count -eq 0) { throw 'Could not read the APK signing certificate digest.' }
if ($qaSignatureText -notmatch '(?m)^Number of signers: 1\s*$') { throw 'QA APK must have exactly one signer.' }
$qaCertRecordPath = Join-Path $qaVerifyRoot '.dev\qa-signing\certificate.json'
if (-not (Test-Path -LiteralPath $qaCertRecordPath)) { $qaCertRecordPath = Join-Path (Split-Path -Parent $ApkPath) 'llava-qa-certificate.json' }
$qaCertRecord = Get-Content -LiteralPath $qaCertRecordPath -Raw | ConvertFrom-Json
foreach ($qaSignerMatch in $qaSignerMatches) {
    if ($qaSignerMatch.Groups[1].Value.ToLowerInvariant() -ne $qaCertRecord.sha256) { throw 'APK was not signed with the prepared local QA identity.' }
}
if ([DateTime]::Parse($qaCertRecord.notAfterUtc).ToUniversalTime() -le [DateTime]::UtcNow) { throw 'QA signing certificate has expired.' }
if ($qaSignatureText -notmatch 'Verified using v2 scheme .*: true') { throw 'APK signature scheme v2 was not verified.' }

$qaAlignmentOutput = & (Join-Path $qaTools.FullName 'zipalign.exe') -c -P 16 -v 4 $ApkPath 2>&1
if ($LASTEXITCODE -ne 0) { throw ('APK 16 KB ZIP alignment failed: ' + ($qaAlignmentOutput -join "`n")) }
$qaApkAnalyzerClasspath = Join-Path $qaLocal.androidSdk 'cmdline-tools\latest\lib\apkanalyzer-classpath.jar'
$qaSdkToolsProperty = '-Dcom.android.sdklib.toolsdir=' + (Join-Path $qaLocal.androidSdk 'cmdline-tools\latest')
$qaManifestOutput = & $qaJava '-Xmx512m' $qaSdkToolsProperty '-classpath' $qaApkAnalyzerClasspath 'com.android.tools.apk.analyzer.ApkAnalyzerCli' manifest print $ApkPath 2> (Join-Path $qaVerifyTemp 'manifest.stderr.log')
if ($LASTEXITCODE -ne 0) { throw "Cannot read APK manifest; see $qaVerifyTemp" }
[xml]$qaManifest = $qaManifestOutput -join "`n"
$qaAndroidNamespace = 'http://schemas.android.com/apk/res/android'
$qaPackage = $qaManifest.manifest.GetAttribute('package')
$qaVersionName = $qaManifest.manifest.GetAttribute('versionName', $qaAndroidNamespace)
$qaVersionCode = $qaManifest.manifest.GetAttribute('versionCode', $qaAndroidNamespace)
$qaApplication = $qaManifest.manifest.application
$qaDebuggable = $qaApplication.GetAttribute('debuggable', $qaAndroidNamespace)
if ($qaPackage -ne 'dev.llava.localchat.qa') { throw "Wrong application ID: $qaPackage" }
if ($qaVersionName -ne $qaExpectedVersion -or [int]$qaVersionCode -ne $qaExpectedCode) { throw 'APK version does not match the current shared Tauri configuration.' }
if ($qaDebuggable -and $qaDebuggable -ne 'false') { throw 'QA release APK must not be debuggable.' }
if ($qaApplication.GetAttribute('usesCleartextTraffic', $qaAndroidNamespace) -ne 'false') { throw 'QA release must disable cleartext traffic.' }
$qaMeta = @{}
foreach ($qaItem in $qaApplication.SelectNodes('meta-data')) {
    $qaMeta[$qaItem.GetAttribute('name', $qaAndroidNamespace)] = $qaItem.GetAttribute('value', $qaAndroidNamespace)
}
if ($qaMeta['dev.llava.qa.buildType'] -ne 'release') { throw 'Manifest does not identify a release build.' }
if ($qaMeta['dev.llava.qa.mobileInference'] -ne 'true' -or $qaMeta['dev.llava.qa.purpose'] -ne 'native-inference-integration') { throw 'APK must identify native model integration capability.' }
$qaBadging = & (Join-Path $qaTools.FullName 'aapt2.exe') dump badging $ApkPath 2>&1
if ($LASTEXITCODE -ne 0 -or ($qaBadging -join "`n") -notmatch "(?m)^application-label:'LLaVA QA'\s*$") { throw 'APK label must be LLaVA QA.' }

$qaLibraries = [Collections.Generic.List[object]]::new()
$qaArchive = [IO.Compression.ZipFile]::OpenRead($ApkPath)
try {
    $qaForbidden = @($qaArchive.Entries | Where-Object { $_.FullName -match '(?i)(\.(p12|jks|keystore|safetensors|pte|ptd)$|password\.dpapi$)' })
    if ($qaForbidden.Count -gt 0) { throw 'QA APK contains signing material or separately delivered model weights.' }
    $qaNativeEntries = @($qaArchive.Entries | Where-Object { $_.FullName -match '^lib/[^/]+/[^/]+\.so$' })
    if ($qaNativeEntries.Count -eq 0) { throw 'APK contains no native libraries.' }
    foreach ($qaEntry in $qaNativeEntries) {
        if ($qaEntry.FullName -notmatch '^lib/arm64-v8a/([^/]+\.so)$') { throw ('Unexpected APK ABI: ' + $qaEntry.FullName) }
        $qaLibraryName = $Matches[1]
        $qaExtracted = Join-Path $qaVerifyTemp $qaLibraryName
        [IO.Compression.ZipFileExtensions]::ExtractToFile($qaEntry, $qaExtracted, $true)
        $qaElfOutput = & $qaReadElf --file-header --program-headers --wide $qaExtracted 2>&1
        if ($LASTEXITCODE -ne 0) { throw "Cannot inspect native ELF: $qaLibraryName" }
        $qaElfText = $qaElfOutput -join "`n"
        if ($qaElfText -notmatch 'Class:\s+ELF64' -or $qaElfText -notmatch 'Machine:\s+AArch64') { throw "Wrong ELF architecture: $qaLibraryName" }
        $qaLoadMatches = [regex]::Matches($qaElfText, '(?m)^\s*LOAD\s+(0x[0-9a-fA-F]+)\s+(0x[0-9a-fA-F]+)\s+0x[0-9a-fA-F]+\s+0x[0-9a-fA-F]+\s+0x[0-9a-fA-F]+\s+.+?\s+(0x[0-9a-fA-F]+)\s*$')
        if ($qaLoadMatches.Count -eq 0) { throw "No ELF LOAD segments: $qaLibraryName" }
        $qaSegmentAlignments = @()
        foreach ($qaLoad in $qaLoadMatches) {
            $qaOffset = [Convert]::ToUInt64($qaLoad.Groups[1].Value.Substring(2), 16)
            $qaVirtual = [Convert]::ToUInt64($qaLoad.Groups[2].Value.Substring(2), 16)
            $qaAlignment = [Convert]::ToUInt64($qaLoad.Groups[3].Value.Substring(2), 16)
            if ($qaAlignment -lt 16384 -or ($qaOffset % 16384) -ne ($qaVirtual % 16384)) { throw "ELF segment is not 16 KB compatible: $qaLibraryName" }
            $qaSegmentAlignments += $qaAlignment
        }
        $qaNativeHash = (Get-FileHash -LiteralPath $qaExtracted -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($qaLibraryName -eq 'libllava_chat_lib.so' -and $NativeLibraryPath) {
            if ($qaNativeHash -ne (Get-FileHash -LiteralPath $NativeLibraryPath -Algorithm SHA256).Hash.ToLowerInvariant()) { throw 'APK native library differs from the library compiled and staged for this build.' }
        }
        if ($qaLibraryName -in @('libllava_engine.so', 'libc++_shared.so') -and $RuntimeLibraryDirectory) {
            if ($qaNativeHash -ne (Get-FileHash -LiteralPath (Join-Path $RuntimeLibraryDirectory $qaLibraryName) -Algorithm SHA256).Hash.ToLowerInvariant()) { throw "Runtime library differs from current build: $qaLibraryName" }
        }
        $qaDynamic = & $qaReadElf --dynamic $qaExtracted 2>&1
        if ($LASTEXITCODE -ne 0) { throw "Cannot inspect ELF dependencies: $qaLibraryName" }
        $qaNeeded = @([regex]::Matches(($qaDynamic -join "`n"), '\(NEEDED\).*\[([^\]]+)\]') | ForEach-Object { $_.Groups[1].Value })
        $qaSystemLibraries = @('libandroid.so', 'liblog.so', 'libm.so', 'libdl.so', 'libc.so', 'libz.so')
        foreach ($qaDependency in $qaNeeded) {
            if ($qaDependency -notin $qaSystemLibraries -and -not $qaArchive.GetEntry("lib/arm64-v8a/$qaDependency")) { throw "Unpackaged ELF dependency: $qaDependency" }
        }
        $qaLibraries.Add([ordered]@{ path = $qaEntry.FullName; sha256 = $qaNativeHash; sizeBytes = $qaEntry.Length; elfLoadAlignments = $qaSegmentAlignments; needed = $qaNeeded })
    }
    if (@($qaLibraries | Where-Object { $_.path -eq 'lib/arm64-v8a/libllava_chat_lib.so' }).Count -ne 1) { throw 'Expected current LLaVA native library is absent.' }
    foreach ($qaRequired in @('libllava_engine.so', 'libc++_shared.so')) {
        if (@($qaLibraries | Where-Object { $_.path -eq "lib/arm64-v8a/$qaRequired" }).Count -ne 1) { throw "Native runtime dependency missing: $qaRequired" }
    }
    $qaCatalogs = @()
    foreach ($qaCatalogName in @('mobile-model.json', 'mobile-qwen.json')) {
        $qaCatalogEntry = $qaArchive.GetEntry("assets/$qaCatalogName")
        if (-not $qaCatalogEntry) { throw "Packaged catalog missing: $qaCatalogName" }
        $qaCatalogReader = [IO.StreamReader]::new($qaCatalogEntry.Open())
        try { $qaPackagedText = $qaCatalogReader.ReadToEnd(); $qaPackagedCatalog = $qaPackagedText | ConvertFrom-Json } finally { $qaCatalogReader.Dispose() }
        $qaExpectedText = Get-Content -LiteralPath (Join-Path $qaVerifyRoot "apps/chat/src-tauri/$qaCatalogName") -Raw
        $qaExpectedCatalog = $qaExpectedText | ConvertFrom-Json
        if ($qaPackagedText.Trim() -cne $qaExpectedText.Trim()) { throw "Packaged catalog mismatch: $qaCatalogName" }
        if ($qaPackagedCatalog.stateLayouts.Count -ne $qaPackagedCatalog.layerCount) { throw 'Incomplete native scheduler metadata' }
        $qaCatalogs += [ordered]@{ id = $qaExpectedCatalog.id; fingerprint = $qaExpectedCatalog.fingerprint; modes = @('resident','compact','hybrid') }
    }
    $qaAssetEntry = $qaArchive.GetEntry('assets/tauri.conf.json')
    if (-not $qaAssetEntry) { throw 'Embedded Tauri configuration is missing.' }
    $qaAssetReader = [IO.StreamReader]::new($qaAssetEntry.Open())
    try { $qaEmbeddedConfig = $qaAssetReader.ReadToEnd() | ConvertFrom-Json } finally { $qaAssetReader.Dispose() }
    if ($qaEmbeddedConfig.identifier -ne $qaPackage -or $qaEmbeddedConfig.version -ne $qaVersionName) { throw 'Embedded Tauri configuration does not match the APK manifest.' }
} finally { $qaArchive.Dispose() }

$qaResult = [ordered]@{
    verifiedAtUtc = [DateTime]::UtcNow.ToString('o')
    apk = $ApkPath
    sha256 = (Get-FileHash -LiteralPath $ApkPath -Algorithm SHA256).Hash.ToLowerInvariant()
    sizeBytes = (Get-Item -LiteralPath $ApkPath).Length
    applicationId = $qaPackage
    applicationLabel = 'LLaVA QA'
    versionName = $qaVersionName
    versionCode = [int]$qaVersionCode
    buildType = 'release'
    debuggable = $false
    purpose = 'native-inference-integration'
    mobileInference = $true
    mobileInferenceDeviceVerified = $false
    models = $qaCatalogs
    runtimeLibrariesComparedToBuild = [bool]$RuntimeLibraryDirectory
    abi = @('arm64-v8a')
    signatureVerified = $true
    certificate = $qaCertRecord
    signatureDetails = @($qaSignatureOutput | ForEach-Object { "$_" } | Where-Object { $_ -notmatch '^Picked up JAVA_TOOL_OPTIONS:' })
    zipAlignment16KiB = $true
    elfAlignment16KiB = $true
    nativeLibraryComparedToBuild = [bool]$NativeLibraryPath
    nativeLibraries = @($qaLibraries.ToArray())
    deviceValidation = 'not performed by this verification script'
}
$qaResult | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath $ReportPath -Encoding utf8
Write-Host "APK signature, release manifest, ARM64, version, SHA256, and 16 KB ZIP/ELF checks passed."
Write-Host "Verification report: $ReportPath"
