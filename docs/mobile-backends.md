# Android 多模型与省内存模式（v0.5.0，2026-10-01）

**v0.6.0 更新**：千问省内存启动门槛为 1.5 GiB，低于 512 MiB 时停止；增加实时内存与层执行监控。最新 APK 和口径说明见[运行状态面板](runtime-monitor.md)。

**v0.5.1 更新**：7B 省内存模式启动门槛降至 2 GiB，运行中低于 512 MiB 时停止。新 APK、保护范围见[内存保护调整](android-memory-guard.md)。下列 v0.5.0 实验和模型包继续保留。

本轮完成 Android APK 内的模型/运行模式选择，以及 Qwen3.5-0.8B 完整原生图文推理与移动模型交付。手机不依赖 Python。没有 Android 设备，以下运行实测来自 Windows 上的 APK 同源 Rust/C++ 核心；APK 的安装、SAF 文件夹导入、手机数值与性能仍待验证。

## 交付与使用

- APK：`dist/android/llava-chat-0.5.0-qa-arm64-release.apk`，versionCode 5000，21,735,978 字节，ARM64 release，debuggable=false。
- APK SHA256：`33f42d13f9205ec1e27d2efde7ed72b1485e5cc7d4de93b8bec4f15d1983d4ad`。
- 签名沿用本机临时 QA RSA3072；v2/v3、ZIP/ELF 16 KiB 对齐、三份原生库来源和动态依赖均已核对。签名私钥不进入交付目录。
- 千问目录：`dist/models/qwen3.5-0.8b-mobile-v1`；便携压缩包：同目录上级的 `qwen3.5-0.8b-mobile-v1.zip`，**ZIP 大小 1,659,593,535 字节（1.66 GB）**，附 SHA256 和 ZIP 校验报告。
- 千问 32 个运行文件共 **2,946,351,007 字节（2.95 GB / 2.74 GiB）**，另附清单、使用说明、原始许可证和模型卡。它包含手机运行组件，不是原始 Transformers 权重目录。
- 原 LLaVA 目录继续保留：`dist/models/llava-1.5-7b-0f3bb08bb85fa8c5`，约 7.48 GB。v0.4 导入过且文件完整的 LLaVA 可复用；新版本只增加可信调度元数据。

安装 APK，将解压后的完整模型文件夹复制到手机。点击顶部模型菜单，选择 Qwen3.5 0.8B 或 LLaVA 1.5 7B，再选择运行模式，点击“导入模型”，选择包含 `mobile-model.json`、`text` 等内容的文件夹本身。不能直接导入 ZIP。保持应用在前台，导入会逐文件校验 SHA256 并复制到私有目录；首次导入千问另需约 3.5 GB 空闲存储，成功后可删除手机上的源文件夹。重新导入时还要保留旧模型与新暂存的空间。

选择保存在 Android 私有目录，每次请求在持有活动任务锁时保存一份选择快照。导入、推理、取消清理期间不能切换；关闭模型弹窗不丢失导入进度。默认 Qwen3.5 + 省内存。Windows 桌面既有 Rust→Python 路径继续使用 LLaVA；本轮的模式选择入口只对 Android 开放。

## 三种运行模式

接口将执行策略抽象为 `resident`、`compact`、`hybrid` 三种 backend，UI 使用易读名称。三者底层都使用 ExecuTorch CPU/XNNPACK，不表示已经有 GPU、NPU 或其他推理引擎。

| 模式 | 权重驻留 | 运行状态 |
| --- | --- | --- |
| 标准 resident | 请求内保留全部解码层 | 各层独立工作区 |
| 省内存 compact | 每次只保留当前解码层 | 保存每层必要状态，共用临时区 |
| 平衡 hybrid | 保留部分层，其余按层加载 | 同 compact，缓存层也恢复自己的状态 |

LLaVA 平衡模式沿用前轮实测选择的 17 个解码层和输出模块，约 2048 MiB PTE 驻留预算；千问保留前 12 个解码层（当前固定策略，尚未做手机成本排序）。文件字节预算不是 RSS 上限。

LLaVA 只保存 K/V；千问的 18 个线性注意力层保存卷积状态与递归矩阵，6 个完整注意力层保存 K/V。状态布局来自固定 PTE 的初始化可变张量，要求形状、精度、边界及所属文件 SHA256 一致。共享工作区仅串行使用，不跨请求复用。取消/异常通过 RAII 释放模型、映射与状态，不强杀执行中的单个算子。

v0.6.0 启动门槛为系统 `MemAvailable`：千问省内存/平衡/标准分别 1.5/4/5 GiB，LLaVA 为 2/6/10 GiB；两种模型的省内存模式在低于 512 MiB 时停止，其他模式低于 1 GiB 时停止。它们是未校准的保守保护值，不能作为实测手机内存或最低配置承诺。

## 千问完整适配

来源固定为 `Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17`，参考 [官方模型](https://huggingface.co/Qwen/Qwen3.5-0.8B)，运行库为 ExecuTorch 1.5.1 固定源码 `3b60683923245cf472b7323426920e15623ba361`。相关论文及正式引用统一收录于 [报告](report.md) 的文献 [4]、[7–14]。

24 个解码层分开导出为 FP32 PTE，避免整模型追踪的内存峰值；GatedDeltaNet 使用上游数学回退，避免依赖当前运行库未注册的专用算子。视觉使用前轮验证的固定 grid 组件，GELU 保留 portable `approximate=tanh`，避免 XNNPACK 分区丢失近似参数。

词嵌入与输出头共享一份 **原检查点 BF16 矩阵**，只读映射 508,559,360 字节。Rust 取行完成词嵌入，C++ 在输出矩阵向量乘时展开 BF16 并用 FP32 累加，复用运行库的 4 线程池；不保留整份 FP32 展开矩阵。输出 RMSNorm 使用原权重的 `1 + weight` 语义。这不是新量化算法，也不是把全模型量化为 BF16。

Rust 读取未经 LLaVA 特殊规则修改的 Qwen tokenizer；关闭 thinking；将 EOS 248046/248044 作为结束标记。图片经 EXIF 校正、居中正方形裁剪、Pillow 等价 bicubic 到 320×320，再按 Qwen 的通道/双帧/patch 排列，产生 400×1536 输入和 100×1024 视觉输出。位置 ABI 为 `[cache_position, temporal, height, width]`，缓存下标与图像压缩后的 mRoPE 坐标分离。该配置上下文 512、最多生成 64 token、单张图片，不包含视频、工具调用、MTP 或思考模式。

## 验证结果与边界

官方 FP32 Transformers 与完整 C++ pipeline 对照：计算题、栈桥图、红图、蓝图及重载后计算题均生成相同 token；首步完整 logits 相对 L2 最大约 **1.05e-5**、最大绝对误差 **1.23e-4**。颜色题、计算题比较到首个 EOS；栈桥图比较前 12 token。不能据此宣称整个模型准确率通过。

APK 同源 Rust/C++ 进一步逐一验证三种模式：tokenizer IDs、像素 FP32 容差、三轴位置、四组完整问答、取消与重启。三种模式生成 token 均与官方对照相同。

| 千问模式 | 进程树峰值 RSS | Job 峰值提交 | 栈桥图后续解码 |
| --- | ---: | ---: | ---: |
| 标准 | 2768 MiB | 2260 MiB | 4.07 token/s |
| 平衡 | 1796 MiB | 1245 MiB | 1.05 token/s |
| 省内存 | 832 MiB | 562 MiB | 0.625 token/s |

硬件 i9-10900F/32 GiB，监督器限制到 6 个逻辑核、低于正常优先级，C++ 内核池 4 线程，GPU 未使用。RSS 为监督器采样的自有进程树总和，可能重复计数共享页；Job 提交不包括所有文件映射驻留页。这些测试包含独立 CLI 和监督器，不包含 Android WebView。构建任务并行、系统页缓存未控制，计时不能作为严格的性能排名或手机预估。实验记录保留原始运行 ID、源文件哈希和日志。

其余回归：4 组 LLaVA HF 提示与 8 组 Pillow 图像字节一致；小型真实 ExecuTorch LLaVA 在三模式下通过图文、缓存、取消/重启；前端 9 个单元测试、29 个浏览器 E2E，Kotlin 导入事务 6 个测试、Tauri Rust 3 个测试、core Rust 5 个测试及 Python 状态布局 9 个测试。另执行真实 7B 的 Rust 省内存图文回归，6 token 与基线完全相同，回答为 `A pier overlooking a lake`，解码约 0.074 token/s；详细结果见实验 JSON。

## 复现入口

先在项目目录 dot-source `scripts/Enter-Dev.ps1`。不要原地编辑或覆盖硬链接的模型权重。

```powershell
./scripts/Build-AndroidRuntime.ps1 -HostRuntime
.venv\Scripts\python.exe scripts/validate_qwen.py --stage mobile-export
.venv\Scripts\python.exe scripts/validate_qwen.py --stage mobile-reference
.venv\Scripts\python.exe scripts/validate_qwen.py --stage mobile-verify
.venv\Scripts\python.exe scripts/prepare_mobile_backends.py
$env:LLAVA_ENGINE_DIR = Join-Path $PWD '.cache/native/host'
cargo build --manifest-path crates/mobile-core/Cargo.toml --release --features native --bins -j 4
.venv\Scripts\python.exe scripts/validate_mobile_rust.py --backend compact
.venv\Scripts\python.exe scripts/validate_mobile_rust.py --backend hybrid
.venv\Scripts\python.exe scripts/validate_mobile_rust.py --backend resident
.venv\Scripts\python.exe scripts/package_mobile_qwen.py
./scripts/Build-AndroidQA.ps1
```

首次还需前轮视觉导出结果；`mobile-export` 是分层重入导出，已有产物只有在对应 adapter 收据及哈希匹配时复用。`package_mobile_qwen.py` 要求三模式宿主验证成功且目录身份一致，校验所有运行文件，生成 ZIP 后再做全成员 CRC 与逐运行文件 SHA256 核对。
