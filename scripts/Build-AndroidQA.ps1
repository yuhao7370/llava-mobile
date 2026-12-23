#requires -Version 7.0
[CmdletBinding()]
param(
    # Validate tools and create/reuse the local QA key without compiling the app.
    [switch]$PrepareOnly
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$qaRoot = [IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
. (Join-Path $PSScriptRoot 'Enter-Dev.ps1')
$qaChatRoot = Join-Path $qaRoot 'apps\chat'
$qaTauriRoot = Join-Path $qaChatRoot 'src-tauri'
$qaAndroidRoot = Join-Path $qaTauriRoot 'gen\android'
$qaSigningRoot = Join-Path $qaRoot '.dev\qa-signing'
$qaCacheRoot = Join-Path $qaRoot '.cache\android-qa'
$qaDeliveryRoot = Join-Path $qaRoot 'dist\android'
$env:CARGO_BUILD_JOBS = '4'
$env:CARGO_HOME = Join-Path $qaRoot '.cache\cargo-home'
$env:CARGO_TARGET_DIR = Join-Path $qaRoot '.cache\cargo-target-android-qa'
$env:GRADLE_USER_HOME = Join-Path $qaRoot '.cache\gradle'
$env:ANDROID_USER_HOME = Join-Path $qaRoot '.cache\android-user'
$env:TEMP = Join-Path $qaCacheRoot 'tmp'
$env:TMP = $env:TEMP
foreach ($qaDirectory in @($qaSigningRoot, $qaCacheRoot, $env:CARGO_HOME, $env:GRADLE_USER_HOME, $env:ANDROID_USER_HOME, $env:TEMP)) {
    New-Item -ItemType Directory -Force -Path $qaDirectory | Out-Null
}
$qaLogPath = Join-Path $qaCacheRoot ('build-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.log')

function Invoke-QACommand {
    param([string]$File, [string[]]$Arguments)
    & $File @Arguments 2>&1 | Tee-Object -FilePath $qaLogPath -Append | Out-Host
    if ($LASTEXITCODE -ne 0) {
        throw "$([IO.Path]::GetFileName($File)) failed (exit $LASTEXITCODE). See $qaLogPath"
    }
}

function Merge-QAConfig {
    param([System.Collections.IDictionary]$Base, [System.Collections.IDictionary]$Overlay)
    foreach ($qaKey in $Overlay.Keys) {
        if ($Overlay[$qaKey] -is [System.Collections.IDictionary] -and $Base[$qaKey] -is [System.Collections.IDictionary]) {
            Merge-QAConfig -Base $Base[$qaKey] -Overlay $Overlay[$qaKey]
        } elseif ($null -eq $Overlay[$qaKey]) {
            $Base.Remove($qaKey)
        } else {
            $Base[$qaKey] = $Overlay[$qaKey]
        }
    }
}

$qaConfig = Get-Content -LiteralPath (Join-Path $qaTauriRoot 'tauri.conf.json') -Raw | ConvertFrom-Json -AsHashtable
$qaOverlay = Get-Content -LiteralPath (Join-Path $qaTauriRoot 'tauri.android.conf.json') -Raw | ConvertFrom-Json -AsHashtable
Merge-QAConfig -Base $qaConfig -Overlay $qaOverlay
if ($qaConfig.identifier -ne 'dev.llava.localchat.qa' -or $qaConfig.productName -ne 'LLaVA QA') {
    throw 'The Android configuration must use the separate QA application ID and label.'
}
$qaVersion = [version]$qaConfig.version
$qaVersionCode = ($qaVersion.Major * 1000000) + ($qaVersion.Minor * 1000) + [Math]::Max(0, $qaVersion.Build)
if ($qaConfig.bundle.android.Contains('versionCode')) { $qaVersionCode = [int]$qaConfig.bundle.android.versionCode }
if ($qaVersionCode -lt 1 -or $qaVersionCode -gt 2100000000) { throw 'Invalid Android versionCode.' }
$qaNdkBin = Join-Path $env:NDK_HOME 'toolchains\llvm\prebuilt\windows-x86_64\bin'
$qaBuildTools = Get-ChildItem -LiteralPath (Join-Path $env:ANDROID_HOME 'build-tools') -Directory |
    Where-Object { $_.Name -match '^\d+\.\d+\.\d+$' } | Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1
if (-not $qaBuildTools) { throw 'Android SDK Build Tools are missing.' }
$qaKeytool = Join-Path $env:JAVA_HOME 'bin\keytool.exe'
$qaJava = Join-Path $env:JAVA_HOME 'bin\java.exe'
$qaApksignerJar = Join-Path $qaBuildTools.FullName 'lib\apksigner.jar'
$qaZipalign = Join-Path $qaBuildTools.FullName 'zipalign.exe'
$qaClang = Join-Path $qaNdkBin ('aarch64-linux-android' + $qaConfig.bundle.android.minSdkVersion + '-clang.cmd')
$qaStrip = Join-Path $qaNdkBin 'llvm-strip.exe'
foreach ($qaToolPath in @($qaKeytool, $qaJava, $qaApksignerJar, $qaZipalign, $qaClang, $qaStrip, (Join-Path $qaNdkBin 'llvm-readelf.exe'), (Join-Path $qaAndroidRoot 'gradlew.bat'))) {
    if (-not (Test-Path -LiteralPath $qaToolPath -PathType Leaf)) { throw "Missing prerequisite: $qaToolPath" }
}
foreach ($qaWritablePath in @($env:CARGO_HOME, $env:CARGO_TARGET_DIR, $env:GRADLE_USER_HOME, $env:npm_config_cache, $env:TEMP)) {
    if (-not [IO.Path]::GetFullPath($qaWritablePath).StartsWith("$qaRoot\", [StringComparison]::OrdinalIgnoreCase)) {
        throw "Build cache is outside the project: $qaWritablePath"
    }
}
$qaInstalledTargets = & rustup target list --installed
if ($LASTEXITCODE -ne 0 -or $qaInstalledTargets -notcontains 'aarch64-linux-android') {
    throw 'Install the aarch64-linux-android Rust target before building.'
}

# The key and DPAPI-encrypted random password never enter source control or dist.
# Password arguments name an environment variable, never contain its value.
$qaKeystore = Join-Path $qaSigningRoot 'llava-qa.p12'
$qaPasswordFile = Join-Path $qaSigningRoot 'password.dpapi'
$qaPublicCertificate = Join-Path $qaSigningRoot 'llava-qa.cer'
$qaCertificateRecord = Join-Path $qaSigningRoot 'certificate.json'
$qaKeyExists = Test-Path -LiteralPath $qaKeystore
$qaPasswordExists = Test-Path -LiteralPath $qaPasswordFile
if ($qaKeyExists -and -not $qaPasswordExists) { throw 'QA key exists but its password is missing. Restore the matching local password; do not replace the key.' }
if (-not $qaPasswordExists) {
    $qaRandomBytes = [Security.Cryptography.RandomNumberGenerator]::GetBytes(48)
    $qaSecret = ConvertTo-SecureString ([Convert]::ToBase64String($qaRandomBytes)) -AsPlainText -Force
    $qaSecret | ConvertFrom-SecureString | Set-Content -LiteralPath $qaPasswordFile -Encoding ascii
    [Array]::Clear($qaRandomBytes, 0, $qaRandomBytes.Length)
} else {
    $qaSecret = ConvertTo-SecureString ((Get-Content -LiteralPath $qaPasswordFile -Raw).Trim())
}
$qaSecretPointer = [IntPtr]::Zero
try {
    $qaSecretPointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($qaSecret)
    $env:LLAVA_QA_STORE_PASS = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($qaSecretPointer)
    if (-not $qaKeyExists) {
        Invoke-QACommand $qaKeytool @('-J-Xmx128m', '-genkeypair', '-noprompt', '-storetype', 'PKCS12', '-keystore', $qaKeystore,
            '-alias', 'llava-qa', '-keyalg', 'RSA', '-keysize', '3072', '-sigalg', 'SHA256withRSA', '-validity', '90',
            '-dname', 'CN=LLaVA Local QA, OU=Temporary UI Testing, O=Local Development',
            '-storepass:env', 'LLAVA_QA_STORE_PASS', '-keypass:env', 'LLAVA_QA_STORE_PASS')
    }
    Invoke-QACommand $qaKeytool @('-J-Xmx128m', '-exportcert', '-keystore', $qaKeystore, '-alias', 'llava-qa',
        '-storepass:env', 'LLAVA_QA_STORE_PASS', '-file', $qaPublicCertificate)
} finally {
    $env:LLAVA_QA_STORE_PASS = $null
    if ($qaSecretPointer -ne [IntPtr]::Zero) { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($qaSecretPointer) }
    $qaSecret.Dispose()
}
$qaCertificate = [Security.Cryptography.X509Certificates.X509Certificate2]::new($qaPublicCertificate)
try {
    if ($qaCertificate.NotAfter.ToUniversalTime() -le [DateTime]::UtcNow) { throw 'The temporary QA certificate has expired. Rotate it deliberately before building another QA release.' }
    if ($qaCertificate.PublicKey.Key.KeySize -ne 3072) { throw 'The QA certificate must have a 3072-bit RSA public key.' }
    $qaCertificateMetadata = [ordered]@{
        purpose = 'Temporary local application and native inference QA; not a production signing identity'
        applicationId = $qaConfig.identifier
        alias = 'llava-qa'
        subject = $qaCertificate.Subject
        sha256 = $qaCertificate.GetCertHashString([Security.Cryptography.HashAlgorithmName]::SHA256).ToLowerInvariant()
        notBeforeUtc = $qaCertificate.NotBefore.ToUniversalTime().ToString('o')
        notAfterUtc = $qaCertificate.NotAfter.ToUniversalTime().ToString('o')
        keyAlgorithm = 'RSA'
        keySize = 3072
        passwordProtection = 'Windows DPAPI CurrentUser; same Windows account and machine required'
    }
    $qaCertificateMetadata | ConvertTo-Json | Set-Content -LiteralPath $qaCertificateRecord -Encoding utf8
} finally { $qaCertificate.Dispose() }

if ($PrepareOnly) {
    Write-Host "QA prerequisites and local signing identity prepared. No frontend, Rust, or Gradle build was run."
    Write-Host "Public certificate record: $qaCertificateRecord"
    return
}

$qaStartedUtc = [DateTime]::UtcNow
# Build the exact runtime used by the exported model before linking Rust. Keep
# Enter-Dev's environment changes in a child process.
Invoke-QACommand 'pwsh' @('-NoProfile', '-File', (Join-Path $PSScriptRoot 'Build-AndroidRuntime.ps1'))
$env:LLAVA_ENGINE_DIR = Join-Path $qaRoot '.cache\native\android-arm64'
New-Item -ItemType Directory -Force -Path $qaDeliveryRoot | Out-Null
$qaRunRoot = Join-Path $qaCacheRoot ('run-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Force -Path $qaRunRoot | Out-Null
Push-Location $qaChatRoot
try {
    if (-not (Test-Path -LiteralPath 'node_modules')) { Invoke-QACommand 'npm.cmd' @('ci') }
    Invoke-QACommand 'npm.cmd' @('run', 'build')
} finally { Pop-Location }

$qaGeneratedKotlin = Join-Path $qaAndroidRoot 'app\src\main\java\dev\llava\localchat\qa\generated'
$qaAssets = Join-Path $qaAndroidRoot 'app\src\main\assets'
New-Item -ItemType Directory -Force -Path $qaGeneratedKotlin, $qaAssets | Out-Null
$qaConfig | ConvertTo-Json -Depth 100 | Set-Content -LiteralPath (Join-Path $qaAssets 'tauri.conf.json') -Encoding utf8
Copy-Item -LiteralPath (Join-Path $qaTauriRoot 'mobile-model.json') -Destination (Join-Path $qaAssets 'mobile-model.json') -Force
Copy-Item -LiteralPath (Join-Path $qaTauriRoot 'mobile-qwen.json') -Destination (Join-Path $qaAssets 'mobile-qwen.json') -Force
@("tauri.android.versionName=$($qaConfig.version)", "tauri.android.versionCode=$qaVersionCode") |
    Set-Content -LiteralPath (Join-Path $qaAndroidRoot 'app\tauri.properties') -Encoding utf8

# These are the environment inputs used by Tauri's Android CLI and build scripts.
# Direct Cargo avoids the CLI's Windows symlink step while still compiling current sources.
$env:WRY_ANDROID_PACKAGE = $qaConfig.identifier
$env:TAURI_ANDROID_PACKAGE_UNESCAPED = $qaConfig.identifier
$env:WRY_ANDROID_LIBRARY = 'llava_chat_lib'
$env:TAURI_CONFIG = $qaConfig | ConvertTo-Json -Depth 100 -Compress
$env:TAURI_ANDROID_PROJECT_PATH = $qaAndroidRoot
$env:WRY_ANDROID_KOTLIN_FILES_OUT_DIR = $qaGeneratedKotlin
$env:CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER = $qaClang
$env:CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS = '-C link-arg=-Wl,-z,max-page-size=16384 -C link-arg=-Wl,-z,common-page-size=16384'
$env:RUSTFLAGS = $null
$env:CARGO_ENCODED_RUSTFLAGS = $null
$env:CC_aarch64_linux_android = $qaClang
$env:AR_aarch64_linux_android = Join-Path $qaNdkBin 'llvm-ar.exe'
$env:CXX_aarch64_linux_android = $qaClang.Replace('-clang.cmd', '-clang++.cmd')
Push-Location $qaTauriRoot
try {
    Invoke-QACommand 'cargo' @('build', '--locked', '--lib', '--release', '--target', 'aarch64-linux-android', '--features', 'tauri/custom-protocol', '-j', '4')
} finally { Pop-Location }

$qaBuiltLibrary = Join-Path $env:CARGO_TARGET_DIR 'aarch64-linux-android\release\libllava_chat_lib.so'
if (-not (Test-Path -LiteralPath $qaBuiltLibrary -PathType Leaf)) { throw 'Cargo succeeded but the ARM64 release library is missing.' }
$qaJniDirectory = Join-Path $qaAndroidRoot 'app\src\main\jniLibs\arm64-v8a'
New-Item -ItemType Directory -Force -Path $qaJniDirectory | Out-Null
$qaStagedLibrary = Join-Path $qaRunRoot 'libllava_chat_lib.so'
Invoke-QACommand $qaStrip @('--strip-unneeded', '-o', $qaStagedLibrary, $qaBuiltLibrary)
$qaJniLibrary = Join-Path $qaJniDirectory 'libllava_chat_lib.so'
Copy-Item -LiteralPath $qaStagedLibrary -Destination $qaJniLibrary -Force
$qaNativeSha256 = (Get-FileHash -LiteralPath $qaStagedLibrary -Algorithm SHA256).Hash.ToLowerInvariant()
if ((Get-FileHash -LiteralPath $qaJniLibrary -Algorithm SHA256).Hash.ToLowerInvariant() -ne $qaNativeSha256) { throw 'Copying the current release library failed verification.' }
foreach ($qaRuntimeLibrary in @((Join-Path $env:LLAVA_ENGINE_DIR 'libllava_engine.so'), (Join-Path $env:NDK_HOME 'toolchains\llvm\prebuilt\windows-x86_64\sysroot\usr\lib\aarch64-linux-android\libc++_shared.so'))) {
    $qaRuntimeName = Split-Path -Leaf $qaRuntimeLibrary
    Invoke-QACommand $qaStrip @('--strip-unneeded', '-o', (Join-Path $qaRunRoot $qaRuntimeName), $qaRuntimeLibrary)
    Copy-Item -LiteralPath (Join-Path $qaRunRoot $qaRuntimeName) -Destination (Join-Path $qaJniDirectory $qaRuntimeName) -Force
}

# The skipped task is safe only here, after the checked Cargo build above.
Push-Location $qaAndroidRoot
try {
    Invoke-QACommand '.\gradlew.bat' @(':app:assembleArm64Release', '-x', ':app:rustBuildArm64Release',
        '--no-daemon', '--max-workers=2', '--console=plain', '-Dorg.gradle.jvmargs=-Xmx2048m -Dfile.encoding=UTF-8',
        ('-PqaNdkVersion=' + (Split-Path -Leaf $env:NDK_HOME)))
} finally { Pop-Location }
$qaUnsignedApk = Join-Path $qaAndroidRoot 'app\build\outputs\apk\arm64\release\app-arm64-release-unsigned.apk'
if (-not (Test-Path -LiteralPath $qaUnsignedApk -PathType Leaf)) { throw 'Unsigned ARM64 release APK was not produced.' }
$qaAlignedApk = Join-Path $qaRunRoot 'aligned-unsigned.apk'
$qaSignedApk = Join-Path $qaRunRoot 'signed.apk'
Invoke-QACommand $qaZipalign @('-P', '16', '-f', '4', $qaUnsignedApk, $qaAlignedApk)

$qaSecret = ConvertTo-SecureString ((Get-Content -LiteralPath $qaPasswordFile -Raw).Trim())
$qaSecretPointer = [IntPtr]::Zero
try {
    $qaSecretPointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($qaSecret)
    $env:LLAVA_QA_STORE_PASS = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($qaSecretPointer)
    Invoke-QACommand $qaJava @('-Xmx512m', '-jar', $qaApksignerJar, 'sign', '--ks', $qaKeystore, '--ks-key-alias', 'llava-qa',
        '--ks-pass', 'env:LLAVA_QA_STORE_PASS', '--key-pass', 'env:LLAVA_QA_STORE_PASS', '--v4-signing-enabled', 'false', '--out', $qaSignedApk, $qaAlignedApk)
} finally {
    $env:LLAVA_QA_STORE_PASS = $null
    if ($qaSecretPointer -ne [IntPtr]::Zero) { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($qaSecretPointer) }
    $qaSecret.Dispose()
}

$qaVerificationPath = Join-Path $qaRunRoot 'verification.json'
& (Join-Path $PSScriptRoot 'Verify-AndroidQA.ps1') -ApkPath $qaSignedApk -NativeLibraryPath $qaStagedLibrary -RuntimeLibraryDirectory $qaRunRoot -ReportPath $qaVerificationPath
$qaDeliveryName = 'llava-chat-' + $qaConfig.version + '-qa-arm64-release'
$qaDeliveryApk = Join-Path $qaDeliveryRoot ($qaDeliveryName + '.apk')
Copy-Item -LiteralPath $qaSignedApk -Destination $qaDeliveryApk -Force
$qaApkHash = (Get-FileHash -LiteralPath $qaDeliveryApk -Algorithm SHA256).Hash.ToLowerInvariant()
if ($qaApkHash -ne (Get-FileHash -LiteralPath $qaSignedApk -Algorithm SHA256).Hash.ToLowerInvariant()) { throw 'Delivery APK copy failed verification.' }
Copy-Item -LiteralPath $qaPublicCertificate -Destination (Join-Path $qaDeliveryRoot 'llava-qa-public.cer') -Force
Copy-Item -LiteralPath $qaCertificateRecord -Destination (Join-Path $qaDeliveryRoot 'llava-qa-certificate.json') -Force
$qaReport = Get-Content -LiteralPath $qaVerificationPath -Raw | ConvertFrom-Json -AsHashtable
$qaReport.apk = $qaDeliveryApk
$qaReport.build = [ordered]@{
    startedUtc = $qaStartedUtc.ToString('o')
    finishedUtc = [DateTime]::UtcNow.ToString('o')
    rustProfile = 'release'
    cargoJobs = 4
    gradleWorkers = 2
    gradleMaxHeapMiB = 2048
    cargoLibrarySha256 = (Get-FileHash -LiteralPath $qaBuiltLibrary -Algorithm SHA256).Hash.ToLowerInvariant()
    packagedLibrarySha256 = $qaNativeSha256
    nativeLibraryMatchesCurrentBuild = $true
    deviceValidation = 'not performed; no Android device available'
    executorchVersion = '1.5.1'
    executorchCommit = '3b60683923245cf472b7323426920e15623ba361'
}
$qaReport | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath (Join-Path $qaDeliveryRoot ($qaDeliveryName + '.verification.json')) -Encoding utf8
"$qaApkHash  $qaDeliveryName.apk" | Set-Content -LiteralPath (Join-Path $qaDeliveryRoot ($qaDeliveryName + '.sha256')) -Encoding ascii
Write-Host "Verified QA release APK: $qaDeliveryApk"
Write-Host "SHA256: $qaApkHash"
