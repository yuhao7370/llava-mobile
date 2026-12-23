# Android 原生模型接入（v0.4.0）

**v0.6.0 更新**：千问省内存启动门槛为 1.5 GiB，低于 512 MiB 时停止；增加实时内存与层执行监控。最新 APK 和口径说明见[运行状态面板](runtime-monitor.md)。

**v0.5.1 更新**：最新包为 `dist/android/llava-chat-0.5.1-qa-arm64-release.apk`。7B 省内存启动门槛 2 GiB，运行余量 512 MiB；详见[内存保护调整](android-memory-guard.md)。

**后续更新（2026-10-01，v0.5.0）**：Android已支持两个模型与三种CPU运行模式，Qwen完整原生模型与release QA APK已交付；无真机验证。最新使用方法和证据见[移动多后端](mobile-backends.md)。以下保留此前阶段的记录。

本轮按“暂无设备，先完成接入和构建”实现。Android 已编入原生推理、分词、图像处理和模型导入；Windows 保留已验证的 Python 监督器路径。当前没有 Android 真机运行结果，不能把下面的宿主测试或 APK 校验当成手机 7B 问答通过。

## 安装与模型导入

1. 安装 `dist/android/llava-chat-0.4.0-qa-arm64-release.apk`。这是 ARM64 release，使用与 v0.3.x 相同的临时 QA 签名，可以覆盖同签名的旧版本。
2. 将整个 `dist/models/llava-1.5-7b-0f3bb08bb85fa8c5` 文件夹复制到手机，例如 `Download/llava-1.5-7b-0f3bb08bb85fa8c5`。保留 `text`、`processor` 和 `vision.pte` 的相对位置。
3. 点击聊天页顶部 **LLaVA → 导入模型**，在系统选择器中选择这个文件夹本身。Android 11 以上不能授权整个 Download 根目录，可进入其下的模型文件夹选择。[Android SAF 限制](https://developer.android.com/training/data-storage/shared/documents-files#access-restrictions)
4. 保持应用在前台直到校验完成，状态从“未就绪”变为“本机”，然后发送文字或添加图片。浏览器仍显示演示；Android 不会在模型缺失或失败时生成演示回复。

模型清单包含 45 个文件，合计 7,484,873,039 字节，约 6.97 GiB。导入时需要这部分空间加 512 MiB 余量；若原始文件也存放在手机内部，应为原件和应用内副本准备约 14 GiB 以上空间。APK 不包含权重。导入成功后，复制到 Download 的原件可自行移走；应用使用私有目录中的校验副本。

本机交付目录使用 NTFS 硬链接复用已校验权重，避免 E 盘再复制约 7 GB。不要直接改写其中的模型文件，因为硬链接与导出源共享内容。重新整理模型可运行：

```powershell
.venv\Scripts\python.exe scripts\prepare_android_model.py
```

## 代码分工与身份

| 部分 | 实现 |
| --- | --- |
| C++ | `native/llava_engine`：同步 Module C ABI、mmap 加载、借用输入、复制输出、异常和有限值检查 |
| Rust | `crates/mobile-core`：Tokenizer、提示词、图片裁剪归一化、分块预填充、逐层 KV、贪心生成与释放 |
| Tauri | `apps/chat/src-tauri/src/mobile.rs`：模型状态、请求、Channel、内存预检、实验记录；共享服务维持单任务与取消 |
| Kotlin | `ModelPlugin.kt`：SAF 文件夹授权、进度、前后台通知；`ModelStore.kt`：流式复制/哈希和目录发布 |
| Python | 准备权重和生成独立测试基线；不在 Android 内运行 |

ExecuTorch 固定为 **1.5.1**，提交 `3b60683923245cf472b7323426920e15623ba361`，与导出所用 wheel 的 `git_version` 相同。检查时官方 Maven 尚未提供匹配版本，因此由固定源码及其子模块构建 XNNPACK、optimized/quantized kernels、Module/Tensor 扩展。Android 使用 NDK 28.2.13676358、API 24、ARM64、共享 libc++，C++ ELF 页对齐 16 KiB。宿主测试另编 Windows DLL，不依赖 Python 扩展 DLL。

文本构建 ID：`0f3bb08bb85fa8c52c8369d7b852b926cc8337e181fc45774856fdfb7126ff74`。移动清单 fingerprint：`77511bd4dff53f2907cc5fd40fbc634d60409e329f160d06658d267eef32f7ec`。清单位于 `apps/chat/src-tauri/mobile-model.json`，同时编入 Rust 和 Android asset。导入程序仅接受 APK 的文件列表及哈希，不信任外部文件夹中的清单。

## 运行与资源边界

- 最多一张图片、6 组历史。沿用桌面系统提示和对话模板，整轮裁剪到 768 token 总预算，预留最多 64 个输出 token。图片占 576 token，文本层数 32，hidden 4096，vocab 32064，预填充块不超过 32 token。
- Rust 加载 tokenizer.json 后，按固定 Transformers 5 的 LlamaTokenizer `legacy=false` 行为，移除旧 normalizer，使用只在首段添加前缀的 Metaspace。单纯读 JSON 会在图片标记后多一个空格 token；独立基线已复现并修复。
- PNG/JPEG/WebP 先按 EXIF 旋转，中心正方形区域按 Pillow 的双三次与逐轴 uint8 舍入缩放至 336×336，再使用 CLIP mean/std、FP32 NCHW。图片原始字节最多 8 MiB、像素最多 2000 万。PNG 基线精确一致；不同 JPEG 解码器可能有 IDCT 舍入差异，尚未做设备容差评测。
- 视觉运行后复制 `[1,576,4096]` 特征并释放视觉模块，再加载 embedding、32 层 decoder、output。每层调用前检查取消，生成以完整文本快照推送，避免拆断 Unicode 后无法修正。
- XNNPACK 线程池设为 4。启动要求系统 `MemAvailable ≥ 10 GiB`，操作边界保留至少 1 GiB；这是初始保守门槛，**不是已测得的 Android 峰值保证**。Android 低内存终止、温控、速度和实际可用内存仍须真机验证。
- 停止、页面重载和退到后台均发出取消；下一次原生操作边界退出并释放模块。不能中断一个正在运行的 C++ 算子，UI 超时后仍保留清理状态。生命周期通道未就绪时拒绝新任务；系统文件夹选择期间不把正常选文件当成取消。
- 导入逐文件流式算 SHA-256，暂存目录完成后才写安装标记并发布。失败/取消删除暂存内容，保留已安装版本；重启后可恢复发布中断留下的旧目录。每次生成核对私有安装标记和全部文件大小，不重复读取约 7 GB 哈希。
- 每次请求结束都释放本请求模型，不做常驻权重缓存。首次回复会包含加载成本。

## 记录与验证

Android 原生记录在应用私有 `files/requests/<requestId>/result.json`；成功记录含运行库/模型身份、输入/输出 token 数、首 token、视觉/加载/预填充时间、解码速度和结束原因。`processVmHwmKiB` 是进程生命周期高水位，不是本次请求独占峰值。请求中的图片和提示副本结束后删除；聊天历史及成功的 metrics 仍在 IndexedDB。原生记录的手机端独立导出入口留待真机验收阶段，当前 release 不开启 WebView 调试。

本轮通过：

| 验证 | 范围 |
| --- | --- |
| Python → Rust 预处理 | 4 组模板/中英文/图片/历史裁剪的 token 精确一致；8 张尺寸/EXIF 样本的 RGB 和归一化 FP32 精确一致；拒绝超预算、额外图片标记与路径越界 |
| 宿主真实原生执行 | 小型随机 LLaVA：FP32 CLIP + 2 层量化 Llama；576 图片 token、分块预填充、KV decode、数值对照、重复执行、取消后重载、缺失模型/错误形状 |
| Kotlin JVM | 6 项：完整安装、错误哈希、过大/截断、取消清理、路径越界、恢复中断发布；未启动 Android Activity |
| Web 与 Windows | 9 前端单元、28 E2E（含导入成功/失败/取消）；Windows 实际 WebView2 交互回归。Android 行为在浏览器用 IPC mock，不是手机测试 |
| APK | release/非 debuggable、版本4000、ARM64、QA 签名、3 个原生库来源、DT_NEEDED 依赖、ZIP/ELF 16 KiB 对齐 |

测试脚本：`verify_mobile_preprocessing.py`、`prepare_mobile_native_test.py`、`mobile-verify`、`mobile-native-verify`。原始身份记录见 `docs/experiments/2026-09-30-android-inference.json`；APK 构建命令见 `android-qa.md`。在项目根目录可复现无设备原生测试：

```powershell
.\scripts\Build-AndroidRuntime.ps1 -HostRuntime
$env:CARGO_HOME = "$PWD\.cache\cargo-home"
$env:CARGO_TARGET_DIR = "$PWD\.cache\mobile-core-target"
$env:LLAVA_ENGINE_DIR = "$PWD\.cache\native\host"
$env:PATH = "$env:LLAVA_ENGINE_DIR;$env:PATH"
cargo build --manifest-path crates/mobile-core/Cargo.toml --locked --bin mobile-verify -j 2
.venv\Scripts\python.exe scripts\verify_mobile_preprocessing.py
.venv\Scripts\python.exe scripts\prepare_mobile_native_test.py
cargo test --manifest-path crates/mobile-core/Cargo.toml --locked --features native -j 2
cargo run --manifest-path crates/mobile-core/Cargo.toml --locked --features native --bin mobile-native-verify -j 2 -- .dev/mobile-native-test
```

Kotlin 事务测试为 Gradle `:app:testArm64DebugUnitTest -x :app:rustBuildArm64Debug`，不启动模拟器。它只测试同一份 `ModelStore` 文件事务，不证明 SAF 文件选择或 release Activity 生命周期已运行。

设备可用后的验收顺序：安装升级 → SAF 导入/取消/错误文件 → 小样本文字 → 示例图与追问 → 生成中停止/退后台/重启 → 内存、耗时和温度 → 正式图集准确率。当前不宣称手机 7B 模型问答、速度或稳定性已通过。
