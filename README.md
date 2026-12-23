# LLaVA Mobile

在 Windows 上把视觉语言模型转换成 ExecuTorch 组件，打包成 Android 应用，在手机 CPU 上进行文字对话和单图问答。应用支持流式输出、取消生成、本地历史，还能查看内存占用和每一层的加载进度。

**第一次部署，建议先选 Qwen3.5 0.8B。** 下载量较小，适合先跑通中文图文问答。想自己把 7B 模型量化到 4 位混合精度，可以直接选 LLaVA 路线。两条路线相互独立。

[准备电脑](#setup) · [下载和导出千问](#qwen) · [量化 LLaVA](#llava) · [构建 APK](#apk) · [安装到手机](#phone) · [排查问题](#faq)

<p align="center">
  <img src="docs/ui-screenshots/mobile-chat.png" width="240" alt="手机布局中的单图问答演示">
  &nbsp;&nbsp;
  <img src="docs/ui-screenshots/runtime-monitor-0.6.png" width="240" alt="运行状态面板，展示内存与解码层进度">
</p>

> 图中为界面预览，监控数字来自测试模拟。项目已在 Windows 上验证原生推理核心，并完成 Android ARM64 QA 包构建与校验。手机安装、模型导入、推理速度和峰值内存仍需真机验证。

## 先选一条路线

| 你的目标 | 按顺序完成 | 最后得到 |
| --- | --- | --- |
| 只看聊天界面 | [浏览器预览](#preview) | 不下载权重的界面演示 |
| 部署中文小模型 | [准备环境](#setup) → [千问](#qwen) → [构建](#apk) → [安装](#phone) | APK、模型目录和可传输的 ZIP |
| 自己量化 7B | [准备环境](#setup) → [LLaVA](#llava) → [构建](#apk) → [安装](#phone) | APK 和量化后的模型目录 |
| 已有配套的 APK 和模型包 | [直接安装](#phone) | 手机端本地推理 |

**一个可用的安装需要两部分。** APK 包含界面、推理引擎和文件校验清单，模型目录包含权重、分词器和图像预处理配置。仓库提供源代码和构建脚本，克隆后不会自动下载权重、模型 ZIP 或 APK。手机端不需要安装 Python。

| 模型 | 原始下载量 | 手机模型目录 | 转换方式 | 省内存模式启动门槛 |
| --- | ---: | ---: | --- | ---: |
| [Qwen3.5 0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | 约 1.77 GB | 约 2.95 GB | 24 层 FP32，词嵌入与输出共享 BF16 权重 | 1.5 GiB |
| [LLaVA 1.5 7B](https://huggingface.co/llava-hf/llava-1.5-7b-hf) | 约 14.13 GB | 约 7.48 GB | 文本 8da4w 混合精度，视觉 FP32 | 2 GiB |

表中大小来自现有构建。千问导出时把部分 BF16 权重展开为 FP32，所以模型目录比原始下载大。启动门槛指 Android 当时的系统可用内存，不能用它推算手机总内存或实际峰值。

<a id="preview"></a>
## 只看界面，先跑浏览器预览

安装 [Git](https://git-scm.com/downloads/win) 和 [Node.js](https://nodejs.org/en/download)（项目使用 Node 24）。打开 PowerShell，切到一个简短、无中文和空格的 NTFS 工作目录，再克隆仓库。后面的模型导出会用到同一分区内的硬链接。

```powershell
git clone https://github.com/yuhao7370/llava-mobile.git
Set-Location llava-mobile
```

只想部署模型，可以直接从这里跳到[准备环境](#setup)。预览界面时运行以下两行。

```powershell
npm.cmd --prefix apps/chat ci
npm.cmd --prefix apps/chat run dev
```

打开 [http://127.0.0.1:1420](http://127.0.0.1:1420)，试试发送图片和切换主题。这里使用演示回复。按 Ctrl+C 停止服务，继续使用仓库根目录下的 PowerShell。

<a id="setup"></a>
## 1. 准备 Windows 构建环境

### 1.1 安装工具

以下命令面向 **Windows x64、PowerShell 7 和 Android ARM64**。模型导出与应用推理均可使用 CPU。建议电脑有 32 GB 内存，千问路线预留 40 GB 磁盘，LLaVA 路线预留 70 GB 或更多，供 SDK、编译缓存、原始权重和中间文件使用。这些是规划建议。实际任务会检查当时的可用内存。

| 工具 | 安装时要选什么 |
| --- | --- |
| [PowerShell 7](https://learn.microsoft.com/powershell/scripting/install/installing-powershell-on-windows)、Git、Node.js 24、[uv](https://docs.astral.sh/uv/getting-started/installation/) | 用 `pwsh` 打开新终端。uv 管理 Python 3.12 和虚拟环境 |
| [Visual Studio 或 Build Tools](https://visualstudio.microsoft.com/downloads/) | 勾选「使用 C++ 的桌面开发」、MSVC x64/x86 工具和 Windows SDK |
| [Rust](https://rustup.rs/) | 使用 Windows 的 stable MSVC 工具链，下面会添加 ARM64 目标 |
| [JDK 21](https://adoptium.net/temurin/releases/?version=21) | 记下包含 `bin\javac.exe` 的安装目录，设置 `JAVA_HOME` |
| [Android Studio](https://developer.android.com/studio) | 在 SDK Manager 中安装 Android SDK Platform 37（本项目用 `android-37.0`）、Build-Tools 37.0.0、Platform-Tools 和 NDK (Side by side) 28.2.13676358。勾选 Show Package Details 可选具体版本 |

SDK Manager 顶部的 **Android SDK Location** 是后面要用的 SDK 根目录。可以同时安装 36 和 37，应用的 `compileSdk` 和 `targetSdk` 均为 37。Gradle 使用仓库自带的 Wrapper，CMake 和 Ninja 随 Python 依赖安装。更多系统安装说明见 [Tauri 开发环境](https://v2.tauri.app/start/prerequisites/)。

### 1.2 创建 Python 环境

还没克隆的读者先执行[克隆命令](#preview)。所有命令都从包含 `pyproject.toml` 的仓库根目录执行。逐块运行，遇到报错先停止，避免用旧文件继续构建。

```powershell
git --version
node --version
uv --version
rustup target add aarch64-linux-android
uv venv .venv --python 3.12 --seed
uv pip install --python .venv\Scripts\python.exe -r requirements\windows.lock.txt
uv pip install --python .venv\Scripts\python.exe --no-deps --no-build-isolation -e .
uv pip check --python .venv\Scripts\python.exe
```

最后一行应显示依赖兼容。`-e .` 把当前目录的 `llava_mobile` 工具装进虚拟环境。请保留锁定版本，尤其是 ExecuTorch 1.5.1 和 PyTorch 2.14.0。千问另有一套 Transformers 环境，在第 2 节创建。

### 1.3 生成本机配置并验证

在没有其他训练任务需要保护的个人电脑上，用 `-Standalone` 明确选择独立运行。脚本会检测 Visual Studio，优先读取 `ANDROID_HOME`、`JAVA_HOME`，并尝试默认 Android SDK 位置。

```powershell
.\scripts\Init-Dev.ps1 -Standalone
```

如果提示路径缺失，按实际安装位置修改下面的示例，再运行一次。路径指向安装根目录，末尾不要加 `bin`。

```powershell
.\scripts\Init-Dev.ps1 -Standalone `
    -AndroidSdk "$env:LOCALAPPDATA\Android\Sdk" `
    -JavaHome 'C:\Program Files\Eclipse Adoptium\jdk-21' `
    -VisualStudio 'C:\Program Files\Microsoft Visual Studio\18\Community'
```

脚本不会覆盖已有的 `.dev/local.json` 或训练监控配置。迁移目录后要检查里面的绝对路径。与训练任务共用电脑时，请省略 `-Standalone`，按[资源保护说明](docs/operations.md)配置本机状态服务，确认任务空闲再启动导出。

```powershell
. .\scripts\Enter-Dev.ps1
python scripts\verify_executorch.py
python -m llava_mobile status
```

第一行开头是**点、空格、点**。每次重新打开终端都要在仓库根目录执行这行。检查小模型输出中是否有 `"status": "passed"` 和 `"backend": "XNNPACK"`。`status` 会列出各阶段能否启动，CPU 路线无需通过 GPU 或整模型 `export` 的检查。

<a id="qwen"></a>
## 2. 路线 A · 下载、导出并打包 Qwen3.5 0.8B

只想量化 LLaVA 的读者直接去[第 3 节](#llava)。以下步骤可以在没有 LLaVA 权重的电脑上独立完成。

### 2.1 安装千问参考环境并下载权重

```powershell
uv venv .venv-qwen --python .venv\Scripts\python.exe
uv pip install --python .venv-qwen\Scripts\python.exe --index https://download.pytorch.org/whl/cpu -r requirements\windows-qwen-reference.lock.txt
uv pip install --python .venv-qwen\Scripts\python.exe --no-deps --no-build-isolation -e .
uv pip check --python .venv-qwen\Scripts\python.exe
python scripts\download_qwen.py
```

继续保持 `.venv` 激活。验证脚本会自动用 `.venv-qwen` 运行 Transformers 参考模型，再用 `.venv` 导出 ExecuTorch。下载脚本固定[权重版本](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)，校验文件和张量索引后更新 `models/manifests/qwen3.5-0.8b-source.json`，应看到 `downloaded_and_verified` 和 488 个张量。

### 2.2 编译电脑端运行库，逐步导出

```powershell
.\scripts\Build-AndroidRuntime.ps1 -HostRuntime
```

首次编译会下载指定版本的 ExecuTorch 源码和子模块。成功后应存在 `.cache/native/host/llava_engine.dll`。接着依次运行六个阶段，任一步失败都会停止循环。

```powershell
foreach ($stage in 'reference','export-vision','lower-vision','mobile-export','mobile-reference','mobile-verify') {
    python scripts\validate_qwen.py --stage $stage
    if ($LASTEXITCODE -ne 0) { throw "千问阶段失败 $stage" }
}
```

| 阶段 | 做了什么 |
| --- | --- |
| `reference` | 运行公开权重，生成后续步骤需要的图片、参考输入和答案 |
| `export-vision`、`lower-vision` | 导出 320×320 视觉组件，转换成手机运行库可加载的 `.pte` 文件并校验输出 |
| `mobile-export` | 导出 24 个解码层，生成共享 BF16 权重和归一化参数 |
| `mobile-reference`、`mobile-verify` | 以相同输入比较 Transformers 和 C++ 的文字、图片推理结果 |

每个阶段的摘要在 `.dev/qwen/<阶段>-latest.json`。修复错误后可从失败的阶段继续，保留 `runs/` 中的参考文件。重新下载或变更模型后，应从头重新验证。

### 2.3 生成手机目录和 ZIP

```powershell
python scripts\prepare_mobile_backends.py --qwen-only
$env:LLAVA_ENGINE_DIR = Join-Path $PWD '.cache\native\host'
$env:CARGO_TARGET_DIR = Join-Path $PWD '.cache\cargo-target'
cargo build --locked --manifest-path crates/mobile-core/Cargo.toml --release --features native --bin mobile-pack-verify -j 4
```

确认编译成功后，分别验证三种内存模式，再创建 ZIP。

```powershell
foreach ($mode in 'compact','hybrid','resident') {
    python scripts\validate_mobile_rust.py --model qwen --backend $mode
    if ($LASTEXITCODE -ne 0) { throw "原生验证失败 $mode" }
}
python scripts\package_mobile_qwen.py
```

检查 `dist/models/qwen3.5-0.8b-mobile-v1/` 和同名 `.zip`、`.zip.sha256`。打包脚本会核对三种模式的模型指纹、ZIP 完整性和运行文件的哈希。复制到手机时可直接使用目录。只做千问的读者现在跳到[构建 APK](#apk)。

<a id="llava"></a>
## 3. 路线 B · 下载并自己量化 LLaVA 1.5 7B

本路线使用 `.venv`，不需要千问环境或独立显卡。**真正生成手机量化权重的是 `export-text`**。可选的 CUDA NF4 参考推理只用于在电脑上做对照。

### 3.1 下载与准备

```powershell
python scripts\download_llava.py
python -m llava_mobile prepare
$image = '.\apps\chat\public\example-pier.png'
python -m llava_mobile preprocess --image $image --check-export-adapter
```

1. 下载脚本从 [Hugging Face 固定版本](https://huggingface.co/llava-hf/llava-1.5-7b-hf/tree/b234b804b114d9e37bb655e11cbbb5f5e971b7a9) 分段下载 3 个权重分片，校验哈希和 686 个张量。网络中断后重新执行同一命令可续传。
2. `prepare` 获取 ExecuTorch 使用的配置和分词器，校验其权重与已下载的版本一致，再通过硬链接复用。完成后会写入 `models/manifests/llava-export-source.json`。
3. `preprocess` 用仓库自带的[栈桥图片](apps/chat/public/example-pier.png)验证输入。重开终端后要重新设置 `$image`。

### 3.2 导出视觉组件，量化文本组件

先执行 `python -m llava_mobile status`，检查 `export-vision`、`export-text` 和 `infer-native`。按[默认资源配置](config/resource-policy.json)，这三步分别需要至少 10.5、10、12.5 GiB 的**可用**内存。请串行运行。

```powershell
python -m llava_mobile export-vision --image $image --vision-precision fp32
python -m llava_mobile export-text --component all --adaptive-precision
```

- **视觉部分**保留 FP32。通过数值校验后生成 `models/bundles/llava-vision-fp32.pte` 和对应清单。实验性的视觉 INT8 还没有通过完整模型的一致性校验。
- **文本部分**分成词嵌入、32 个解码层和输出层。大部分线性层使用动态 8 位激活和分组 4 位权重（8da4w，每组 128，BF16 缩放因子）。词嵌入保留 FP32。
- **自适应回退**只在某一层数值验证失败时，尝试保留该层的下投影或额外的注意力输出投影为 FP32。内存不足或超时需要单独处理。中断后重新运行完整的 `export-text` 命令即可复用已验证的组件。

成功时，最后的输出应有 `published_bundle`。用下面的命令检查本机文本清单，确认 `component_count` 为 34，且 `components_verified` 为 `True`。

```powershell
Get-Content .\models\manifests\llava-text-xnnpack.json -Raw |
    ConvertFrom-Json | Select-Object component_count, components_verified, bundle_manifest
```

### 3.3 在电脑上试答并生成手机模型目录

```powershell
python -m llava_mobile infer-native --image $image --max-new-tokens 40
python scripts\prepare_android_model.py
```

第一步应返回 `succeeded` 和一段描述图片的回答。第二步再次校验视觉、文本和分词器文件，把手机目录放到 `dist/models/llava-1.5-7b-<构建编号>/`，并更新 APK 要使用的 `apps/chat/src-tauri/mobile-model.json`。构建编号取决于本次导出，请使用命令打印的实际目录。

<details>
<summary>可选 · 用 NVIDIA 显卡运行 NF4 参考推理</summary>

这一步需要独立的 CUDA 环境。先检查 `status` 中的 `reference-nf4`。默认要求 GPU 0 至少有 6.5 GiB 空闲显存，并且电脑还有 12.5 GiB 可用内存。

```powershell
uv venv .venv-gpu --python .venv\Scripts\python.exe
uv pip install --python .venv-gpu\Scripts\python.exe --no-deps -r requirements\windows-gpu.lock.txt
uv pip install --python .venv-gpu\Scripts\python.exe --no-deps --no-build-isolation -e .
uv pip check --python .venv-gpu\Scripts\python.exe
.\.venv-gpu\Scripts\python.exe -m llava_mobile infer --image $image --precision nf4 --max-new-tokens 40
```

此命令进行一次对照推理。打包到手机仍需第 3.2、3.3 节的 ExecuTorch 组件。

</details>

<a id="apk"></a>
## 4. 构建和校验 Android APK

两条路线在这里汇合。要让一个 APK 支持自己导出的两种模型，先分别执行第 2、3 节，再构建一次。只部署其中一种时，保留仓库里另一种模型的默认清单即可。

> **先生成模型目录，再编译 APK。** 应用只接受 APK 内置清单列出的文件和 SHA-256。重新导出后如果清单变化，请重新构建、安装 APK 并导入配套的模型目录。仅替换手机上的 JSON 无法更新应用内置清单。

```powershell
.\scripts\Build-AndroidQA.ps1 -PrepareOnly
.\scripts\Build-AndroidQA.ps1
```

第一行检查 JDK、SDK、NDK 和 Rust 目标，首次运行会创建仅用于测试的签名。第二行编译 ExecuTorch、前端和 Rust 库，调用 Gradle 打包 ARM64 release，再完成签名与校验。首次需要联网下载源码和工具依赖。仓库已包含定制的 Android 工程，请保留现有工程，避免重新执行 `tauri android init`。

看到 `Verified QA release APK` 后，可以再做一次独立检查。

```powershell
$apk = '.\dist\android\llava-chat-0.6.0-qa-arm64-release.apk'
.\scripts\Verify-AndroidQA.ps1 -ApkPath $apk
Get-FileHash -Algorithm SHA256 -LiteralPath $apk
Get-Content .\dist\android\llava-chat-0.6.0-qa-arm64-release.sha256
```

两处哈希应相同，忽略大小写。`dist/android/` 还包含校验报告和公开证书。测试签名有效期 90 天，私钥和本机加密密码保存在 `.dev/qa-signing/`。不要提交或分享这个目录。正式发布应用时需另行管理长期签名。

<a id="phone"></a>
## 5. 安装到手机并验证第一轮问答

使用支持 `arm64-v8a` 的 Android 设备，应用最低 API 为 24。可以通过 USB 文件传输复制 APK 和模型文件夹，也可使用下面的 [ADB 命令](https://developer.android.com/tools/adb)。使用 ADB 时，先在手机开发者选项开启 USB 调试，用数据线连接并确认授权。

### 5.1 安装应用

```powershell
adb devices -l
adb shell getprop ro.product.cpu.abilist
adb install -r .\dist\android\llava-chat-0.6.0-qa-arm64-release.apk
```

设备应显示 `device`，ABI 列表应包含 `arm64-v8a`，安装完成后显示 `Success`。如果安装了其他人构建的同名应用，签名可能不同，请先看[排查问题](#faq)。

### 5.2 复制一种模型

如果拿到的是 ZIP，先在电脑上解压。以下命令**只选一组**。应用会把文件校验后再复制到私有目录，手机需要同时容纳源文件和应用内副本。首次建议千问预留 7 GB，LLaVA 预留 16 GB 以上。

**千问**

```powershell
adb push .\dist\models\qwen3.5-0.8b-mobile-v1 /sdcard/Download/
```

**LLaVA**

```powershell
$modelId = (Get-Content .\apps\chat\src-tauri\mobile-model.json -Raw | ConvertFrom-Json).id
adb push ".\dist\models\$modelId" /sdcard/Download/
```

### 5.3 导入和试用

1. 打开 **LLaVA QA**，点击顶部模型菜单，选择刚复制的模型，先用「省内存」模式。
2. 点击「导入模型」，进入手机的 Download，选中同时包含 `mobile-model.json`、`vision.pte`、`text/` 和 `processor/` 的那一级目录。不要选择 ZIP、单个文件或整个 Download。
3. 保持应用在前台，等待文件校验和复制完成。看到「本机」后，先问「2 + 3 等于几？」再添加一张图片提问「这张图里有什么？」。
4. 打开顶部「运行状态」，检查生成进度、已执行层数和进程内存。确认能重新打开应用并成功推理后，可移走 Download 中的源目录，保留电脑上的模型包。

| 运行模式 | 解码层如何加载 | 千问启动门槛 | LLaVA 启动门槛 |
| --- | --- | ---: | ---: |
| 省内存 | 逐层加载，共用工作区 | 1.5 GiB | 2 GiB |
| 平衡 | 部分层常驻，其余按需加载 | 4 GiB | 6 GiB |
| 标准 | 一次请求中保留全部解码层 | 5 GiB | 10 GiB |

三种模式均使用 CPU。省内存模式下，系统可用内存低于 512 MiB 会在下一次检查时停止，其他模式为 1 GiB。切到后台会取消生成。当前每次支持一张图片，最多生成 64 个 token。更多限制见[运行监控](docs/runtime-monitor.md)和[模型与内存模式](docs/mobile-backends.md)。

<a id="faq"></a>
## 常见问题

| 现象 | 处理方法 |
| --- | --- |
| `Missing local environment configuration` 或找不到 Python 包 | 从仓库根目录执行第 1 节。检查 `.dev/local.json`，重新加载 `Enter-Dev.ps1`，用 `python -c "import sys; print(sys.executable)"` 确认当前使用 `.venv` |
| `training_state_unknown` | 有训练监控时检查本机状态服务。没有训练任务、没有配置监控时运行 `.\scripts\Init-Dev.ps1 -Standalone`。已有配置会保留 |
| `deferred`、`busy` 或 `insufficient_available_memory` | 先看 `python -m llava_mobile status`，等前一个任务结束或释放内存再重试。检查 `runs/<运行编号>/run.json` 和 `worker.log` |
| `flatc.exe`、`cl.exe` 或 `ninja` 找不到 | 确认安装了 C++ 工作负载和锁定依赖，重新加载开发环境。检查 `Get-Command cl.exe,ninja,cmake,flatc` |
| 千问提示缺少 `lower-vision-latest.json` 或 DLL | 先编译 `-HostRuntime`，按第 2.2 节从 `reference` 开始，检查首个失败的阶段 |
| 下载中断、模型目录冲突 | 网络中断可重跑下载。若提示哈希不符或 `existing_pack_mismatch`，先备份并移开旧的同名交付目录，再用同一批导出结果重新打包。不要原地改写硬链接文件 |
| 构建失败 | 看 `.cache/android-qa/` 下最新的构建日志和 `.dev/runtime-android-build.log`。核对 SDK 37、NDK 版本、JDK 21 与 Rust ARM64 目标 |
| `ConvertTo-SecureString` 无法读取旧签名 | 回到创建签名的 Windows 账户和机器。新电脑第一次构建可用全新克隆生成自己的 QA 签名，保留原机器的 `.dev/qa-signing/` |
| `INSTALL_FAILED_UPDATE_INCOMPATIBLE` | 优先用原签名构建。更换签名前先保存需要的聊天数据和模型包，卸载旧版会删除应用私有数据 |
| 导入时缺文件或校验失败 | 检查所选目录层级、剩余空间和 APK 是否与模型包来自同一次构建。不要直接导入 Hugging Face 的 `.safetensors` |
| 能否直接换成另一个模型 | 本教程支持表中的两个固定版本。其他模型还需适配导出图、分词和图像预处理、缓存布局及原生运行时 |

## 继续开发

- [前端与桌面应用](apps/chat/README.md) · [桌面推理](docs/desktop-inference.md) · [Android 原生接口](docs/android-inference.md)
- [量化实验](docs/text-runtime-plan.md) · [按层加载](docs/llava-layer-streaming.md) · [KV 缓存与共享工作区](docs/llava-compact-state.md)
- [模型工具](src/llava_mobile/) · [Rust 推理核心](crates/mobile-core/) · [C++ 引擎](native/llava_engine/) · [实验记录](docs/experiments/)

部分文档按开发时间保留了旧版路径、门槛和 APK 名称。首次部署按本页的 v0.6.0 流程操作。模型许可与使用条件请分别查阅 [LLaVA 模型卡](https://huggingface.co/llava-hf/llava-1.5-7b-hf)和 [Qwen 模型卡](https://huggingface.co/Qwen/Qwen3.5-0.8B)。示例图片来自 [LLaVA 项目](https://llava-vl.github.io/static/images/view.jpg)。
