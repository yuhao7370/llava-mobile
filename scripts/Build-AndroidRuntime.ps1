#requires -Version 7.0
param([switch]$HostRuntime)
$ErrorActionPreference = 'Stop'
$runtimeRoot = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot 'Enter-Dev.ps1')
$runtimeRevision = '3b60683923245cf472b7323426920e15623ba361'
$runtimeSource = Join-Path $runtimeRoot '.cache/native/executorch-1.5.1'
$runtimeIncludeRoot = Join-Path $runtimeRoot '.cache/native/executorch'
$runtimeLog = Join-Path $runtimeRoot ('.dev/runtime-' + $(if ($HostRuntime) { 'host' } else { 'android' }) + '-build.log')
$env:TEMP = Join-Path $runtimeRoot '.cache/native/tmp'; $env:TMP = $env:TEMP
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
if (-not (Test-Path (Join-Path $runtimeSource '.git'))) {
  git -c core.longpaths=true clone --depth 1 --branch v1.5.1 --filter=blob:none https://github.com/pytorch/executorch.git $runtimeSource
  if ($LASTEXITCODE -ne 0) { throw 'ExecuTorch source checkout failed' }
}
if ((git -C $runtimeSource rev-parse HEAD).Trim() -ne $runtimeRevision) { throw 'Unexpected ExecuTorch source revision' }
if (-not (Test-Path $runtimeIncludeRoot)) { New-Item -ItemType Junction -Path $runtimeIncludeRoot -Target $runtimeSource | Out-Null }
if ([IO.Path]::GetFullPath((Get-Item $runtimeIncludeRoot).Target) -ne [IO.Path]::GetFullPath($runtimeSource)) { throw 'Unexpected ExecuTorch include junction' }
$runtimeSubmodules = @('backends/xnnpack/third-party/FP16','backends/xnnpack/third-party/FXdiv','backends/xnnpack/third-party/XNNPACK','backends/xnnpack/third-party/cpuinfo','backends/xnnpack/third-party/pthreadpool','kernels/optimized/third-party/eigen','third-party/flatbuffers','third-party/flatcc','third-party/pocketfft','third-party/json','third-party/gflags')
git -C $runtimeSource submodule update --init --recursive --depth 1 --jobs 4 -- @runtimeSubmodules
if ($LASTEXITCODE -ne 0) { throw 'ExecuTorch submodule setup failed' }
$runtimeFlatBuild = Join-Path $runtimeRoot '.cache/native/flatbuffers-host'
$runtimeFlatc = Join-Path $runtimeFlatBuild 'flatc.exe'
if (-not (Test-Path $runtimeFlatc)) {
  cmake -S (Join-Path $runtimeSource 'third-party/flatbuffers') -B $runtimeFlatBuild -G Ninja -DCMAKE_BUILD_TYPE=Release -DFLATBUFFERS_BUILD_TESTS=OFF -DFLATBUFFERS_BUILD_FLATLIB=OFF -DFLATBUFFERS_BUILD_FLATC=ON -DFLATBUFFERS_INSTALL=OFF
  if ($LASTEXITCODE -ne 0) { throw 'flatc configure failed' }
  cmake --build $runtimeFlatBuild --target flatc -j 4
  if ($LASTEXITCODE -ne 0) { throw 'flatc build failed' }
}
$runtimeBuild = Join-Path $runtimeRoot $(if ($HostRuntime) { '.cache/native/host' } else { '.cache/native/android-arm64' })
$runtimeFlatccBuild = Join-Path $runtimeRoot '.cache/native/flatcc-host'
$runtimeFlatcc = Join-Path $runtimeSource 'third-party/flatcc/bin/flatcc.exe'
if (-not (Test-Path $runtimeFlatcc)) {
  cmake -S (Join-Path $runtimeSource 'third-party/flatcc') -B $runtimeFlatccBuild -G Ninja -DCMAKE_BUILD_TYPE=Release -DFLATCC_TEST=OFF -DFLATCC_ALLOW_WERROR=OFF -DFLATCC_INSTALL=OFF -DCMAKE_POLICY_VERSION_MINIMUM=3.5
  if ($LASTEXITCODE -ne 0) { throw 'flatcc configure failed' }
  cmake --build $runtimeFlatccBuild --target flatcc_cli -j 4
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path $runtimeFlatcc)) { throw 'flatcc build failed' }
}
$runtimeArgs = @('-S', (Join-Path $runtimeRoot 'native/llava_engine'), '-B', $runtimeBuild, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', "-DEXECUTORCH_ROOT=$runtimeIncludeRoot", "-DFLATC_EXECUTABLE=$runtimeFlatc", "-DFLATCC_EXECUTABLE=$runtimeFlatcc", "-DPYTHON_EXECUTABLE=$runtimeRoot/.venv/Scripts/python.exe", '-DCMAKE_POLICY_VERSION_MINIMUM=3.5')
if (-not $HostRuntime) { $runtimeArgs += @("-DCMAKE_TOOLCHAIN_FILE=$env:NDK_HOME/build/cmake/android.toolchain.cmake", '-DANDROID_ABI=arm64-v8a', '-DANDROID_PLATFORM=android-24', '-DANDROID_STL=c++_shared') }
cmake @runtimeArgs *> $runtimeLog
if ($LASTEXITCODE -ne 0) { Get-Content $runtimeLog -Tail 35; throw 'Native runtime configure failed' }
cmake --build $runtimeBuild --target llava_engine -j 4 *>> $runtimeLog
if ($LASTEXITCODE -ne 0) { Get-Content $runtimeLog -Tail 40; throw 'Native runtime build failed' }
Write-Host "Native runtime built: $runtimeBuild"
