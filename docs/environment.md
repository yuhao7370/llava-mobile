# 本机开发环境

> 2026-10-01：增加独立 `.venv-qwen`，用于 Qwen3.5-0.8B 参考验证：PyTorch 2.14.0+cpu、Transformers 5.18.0、tokenizers 0.23.2。原有 LLaVA 环境保持不变。依赖锁定文件 `requirements/windows-qwen-reference.lock.txt`；实验与兼容性结论见 `qwen-validation.md`。

> 2026-09-30 追加：其他训练结束后已在 E 盘创建独立 `.venv-gpu`。原 `.venv` 继续用于 CPU/ExecuTorch 导出。GPU 环境 PyTorch 2.14.0+cu126、torchvision 0.29.0+cu126、bitsandbytes 0.50.2；RTX 3070 驱动 616.92，CUDA 检测和真实 7B NF4 推理通过。依赖见 `requirements/windows-gpu.lock.txt`，复现与资源门槛见 `docs/operations.md`。历史安装和训练保护记录保留在下文。

当前项目目录为 `E:\Projects\llava-mobile`。2026-09-29 已从 C 盘中文目录迁移，并在新目录重新创建 Python 虚拟环境；小模型导出与执行、依赖检查和 SDK 路径检查再次通过。

本次准备范围：Windows 本机的 Python 模型导出与 CPU 推理、Rust / Tauri 桌面开发、Android ARM64 编译工具链，以及 LLaVA 7B 原始权重下载。环境验证使用小模型和独立验证程序，尚未验证完整 LLaVA 模型生成或手机端 LLaVA 推理。

## 进入环境

在工作区的 PowerShell 中运行：

```powershell
. .\scripts\Enter-Dev.ps1
```

脚本为当前 PowerShell 加载 Visual Studio C++ 环境、项目 `.venv`、Android SDK / NDK、JDK 和本地 Tauri CLI。机器路径保存在 `.dev/local.json`；没有覆盖系统级 PATH 或其他 Python 环境。

项目验证命令：

```powershell
python .\scripts\verify_executorch.py
python -m executorch.examples.models.llava.export_llava --help
uv pip check --python .venv\Scripts\python.exe
tauri info
adb devices -l
```

## 已配置版本

| 组件 | 版本 / 位置 |
|---|---|
| Python | 3.12.14，项目 `.venv` |
| PyTorch | 2.14.0+cpu |
| torchvision | 0.29.0 |
| ExecuTorch | 1.5.1 |
| TorchAO | 0.18.0 |
| Transformers | 5.0.0rc1，来自上游固定依赖组合 |
| Optimum ExecuTorch | commit `585799cf7039d376d2ac4848b5ef0b501f60679e` |
| Rust / Cargo | 1.97.0，MSVC 工具链 |
| Tauri CLI | 2.12.0，项目 `.tools/tauri` |
| Node / npm / pnpm | 24.19.0 / 11.17.0 / 11.21.0 |
| Visual Studio | Community 2026，MSVC 19.51 |
| WebView2 | 154.0.4258.37 |
| Java | Temurin 21.0.12.1 |
| CMake / Ninja | Python 环境 3.31.10 / 1.13.2；另安装 Android SDK CMake 3.31.6 |
| Android NDK | r28c，28.2.13676358 |
| Android SDK | 项目使用 E 盘的 36 / 37.0 与对应 Build Tools；其他项目原有 34 / 35 保留在其原 SDK |

完整 Python 固定清单是 `requirements/windows.lock.txt`，手工选定的直接依赖是 `requirements/environment.in`。Optimum 的 commit 来自 ExecuTorch v1.5.1 自带的依赖固定文件。

该 Python 环境使用 CPU 版 PyTorch，已经验证 XNNPACK 路径；没有在本次配置 CUDA 版 PyTorch。主机现有 RTX 3070 8GiB 显存不影响这条 CPU 导出 / 运行路径。

## 路径安排

- Android SDK：`E:\Projects\llava-mobile\.tools\android-sdk`。本项目新增的 SDK / NDK 组件已迁入；平台工具、命令行工具和许可证文件从已有 SDK 复制。
- 模型产物目录：`E:\Projects\llava-mobile\.cache\runtime\artifacts`。
- Hugging Face 缓存：产物目录下的 `huggingface`，由启动脚本设置 `HF_HOME`。
- 独立编译验证程序：`E:\Projects\llava-mobile\.tools\runtime-verification\environment-smoke`。
- Java 套接字临时目录：`E:\Projects\llava-mobile\.cache\runtime\tmp`。
- uv、npm、Gradle、Rust 编译产物、PyTorch 和绘图缓存：由环境脚本定向到项目 `.cache` 下。

迁移前发现 ExecuTorch Windows 原生模型加载器不能正常打开中文路径下的 `.pte`；同一文件放到 ASCII 目录后运行成功。当前项目目录、原生构建目录和模型目录均采用 ASCII 路径。

Codex 的 MSIX 环境会重定向部分 AppData 路径。Java 在默认临时目录创建 Unix-domain socket 时出现 `Unable to establish loopback connection`；指定短目录后的 `Pipe.open()` 验证通过。启动脚本通过当前会话的 `JAVA_TOOL_OPTIONS` 设置 `jdk.net.unixdomain.tmpdir`，不修改全局 JDK 配置。[Java 套接字目录说明](https://docs.oracle.com/en/java/javase/21/core/java-networking.html)

Tauri 标准 Android 构建命令在链接原生库时需要 Windows 符号链接权限，当前系统未启用。常规开发可在 Windows 设置中开启开发者模式；本次没有修改这一系统设置，改用复制已编译 `.so` 后直接调用 Gradle 的方式验证打包。跳过的仅是已成功完成的 Rust 编译任务，不能对未编译或过期的库照搬该步骤。

## 验证记录

- Python 依赖检查通过：`uv pip check` 没有依赖冲突。
- LLaVA 导出 CLI 能加载完整依赖并输出 `--help`，未触发权重下载。
- 小型 Linear + ReLU 模型完成 PyTorch 导出、XNNPACK 降低与 `.pte` 执行；与 PyTorch 参考结果的最大绝对误差约 `1.19e-7`。
- Tauri 2.12.0 Windows 调试程序编译成功；这是静态页面验证工程，不是项目正式 UI。
- C++17 验证程序在 Windows 上构建并运行，返回 `CPP_ENVIRONMENT_PASS 42`。
- 同一 C++ 程序使用 NDK r28c 交叉编译成功，产物确认为 ELF64 / AArch64。
- Android SDK Platform 36、Build Tools 36.0.0、NDK r28c、SDK CMake 3.31.6 已安装并核对。
- Tauri 2.12.0 当前模板使用 API 37，已追加安装 `platforms;android-37.0` 与 `build-tools;37.0.0`；SDK 仓库的实际平台标识带 `.0`。
- Tauri Android Rust 库编译成功；复制该库后由 Gradle 完成 ARM64 调试 APK 打包（`BUILD SUCCESSFUL`，62 个任务）。APK 签名验证通过，包内包含 `lib/arm64-v8a/libapp_lib.so`。
- ADB 工具可用，但检查时设备列表为空，尚未完成真机安装或运行验证。

原始小模型结果保存在 `.dev/verification/executorch-smoke.json`，原生编译及 APK 路径保存在 `.dev/verification/native-builds.json`。Tauri 验证应用只有静态页面，不包含 LLaVA，也不能据此宣称手机推理已完成。

本次 APK 的打包命令为：

```powershell
# 仅在当前构建的 ARM64 Rust 库已经生成并复制到 jniLibs 后使用。
# 在验证工程 src-tauri/gen/android 目录执行。
.\gradlew.bat :app:assembleArm64Debug -x :app:rustBuildArm64Debug --console=plain --no-daemon
```

正式项目优先采用正常的 Tauri 构建流程；当前系统需先具备符号链接权限，或明确设计自动复制原生库的构建步骤。

## 复现依赖

在另一个已有 Python 3.12、uv、Git 的 Windows 环境中：

```powershell
uv venv .venv --python 3.12 --seed
uv pip install --python .venv\Scripts\python.exe --index-url https://pypi.org/simple -r requirements\windows.lock.txt
npm install --prefix .tools\tauri --save-dev --save-exact @tauri-apps/cli@2.12.0
```

随后按照实际安装位置重新生成 `.dev/local.json`，其字段为 `androidSdk`、`ndkVersion`、`javaHome`、`visualStudio`、`tauriSmoke`、`artifactsRoot` 和 `javaSocketTemp`。这些是本机配置，不适合提交到共享仓库。

## 下一步

固定版本权重、GPU NF4 参考推理、分组件 ExecuTorch 导出和 Windows CPU 完整图文问答均已完成本机验证，证据见 `docs/report.md`。下一步为正式 Tauri 界面、独立 C++/Rust 或 Android 原生桥接，以及手机部署。用户已确认当前没有安装雷电模拟器；2026-09-30 复查 ADB 列表仍为空，小米手机连接后再记录 ABI、内存和系统版本，进行真机推理基线。iOS 构建验证需要 macOS / Xcode。

当前 Codex 任务仍绑定旧目录，因此旧目录仅保留 `MOVED.md`。在应用中重新选择 `E:\Projects\llava-mobile` 作为项目入口；本轮迁移后的命令均从 E 盘执行。

旧虚拟环境备份 `.venv-before-migration` 保留在 E 盘：自动审批策略拒绝了该备份的删除操作，未返回更具体原因。当前 `.venv` 已重新创建并验证，正常开发使用它。

## LLaVA 权重记录

- 来源：`llava-hf/llava-1.5-7b-hf`。
- 固定 revision：`b234b804b114d9e37bb655e11cbbb5f5e971b7a9`。
- 共 16 个模型相关文件，14,131,146,106 字节（约 14.13GB）。
- 3 个 safetensors 分片及 tokenizer 的 LFS SHA256 与服务器元数据一致；全部文件大小通过检查。
- safetensors 头部中的 686 个张量与分片索引完全一致。
- `AutoConfig`、`LlavaProcessor`、分词与 `1×3×336×336` 图像预处理的离线检查通过；没有在该检查中加载完整权重。
- 清单：`models/manifests/llava-source.json`；预处理验证：`.dev/verification/llava-processor.json`。

后续检查发现 ExecuTorch 1.5.1 的 LLaVA 示例固定 revision 为 `a272c74b2481d8aff3aa6fc2c4bf891fe57334fb`，与本地下载 revision 不同。已对照服务器元数据核实：两个 revision 的三个权重分片 SHA256 全部相同，可以复用现有大文件。正式推理与导出前仍需统一配置、processor 和 tokenizer；本次比较不等于完整模型兼容性已经通过。记录见 `models/manifests/llava-compatibility.json`。

下载曾在长连接传输时停顿；下载脚本使用官方 HTTPS 端点的有界 Range 请求，并记录完整分段用于续传。最终哈希验证后才写入成功清单。脚本使用文件锁避免多个实例同时操作同一下载。
