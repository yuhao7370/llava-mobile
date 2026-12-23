# ExecuTorch 多模态手机应用开发计划与技术栈说明

> **后续补充：** 用户提出 Tauri 与跨平台 UI 方向，见 `docs/tauri-architecture.md`。本机已完成 Python 小模型导出与执行、Tauri Windows 编译和 Android ARM64 APK 打包验证；实际验证记录及符号链接权限限制见 `docs/environment.md`。本文的原始 Demo 方案保留为模型部署基线；正式 UI 选型以补充方案和后续确定结果为准。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. 本文保留最初的实施计划；当前环境与权重进度见 `docs/environment.md`。项目已迁至 `E:\Projects\llava-mobile`。

**Goal:** 在用户的小米 17 Pro Max 顶配上，完成基于 ExecuTorch 的 LLaVA 图文问答应用，并提供可复现的量化实验和课程演示材料。

**Architecture:** 电脑端使用 Python 准备、量化、导出和评估模型；手机端复用官方 Android Demo 与 ExecuTorch C++ 运行时，首版采用 XNNPACK CPU 后端。Android 平台代码沿用 Demo 的 Java 实现；Rust 优先作为可选开发工具，手机端 Rust 业务层列为后续扩展。

**Tech Stack:** Python、PyTorch、ExecuTorch、TorchAO / PT2E、C++17、XNNPACK、Android Studio、Java、Gradle、Android NDK / CMake；Rust 可选。

**Spec:** 工作区根目录《50_基于ExecuTorch的多模态大模型手机部署应用开发_丛玉来.pdf》，以及用户补充：熟悉 Rust / Python / C++，使用小米 17 Pro Max 顶配，希望借助 AI 快速完成。

**状态与时间假设:** 2026-09-29 制定；这是待实施计划，尚未安装产品依赖、导出模型或进行真机验证。按单人每天 6–8 小时集中开发、AI 辅助编码安排 5 天主线，预留 2 天解决导出、构建和设备问题。预计 2–3 天形成基础演示；这些是排期目标，不是已验证的工期保证。

## Global Constraints

- 基本要求 70 分：部署 LLaVA，完成图像理解、视觉问答与多模态交互。
- 进阶最多 30 分：其他模型 10、不同精度量化并部署到手机 10、量化影响分析 10、界面交互 5、对话记录 5；条目合计 40 分，计分上限仍是 30 分。
- 需求中的手机物理内存要求是 ≥16GB。用户已给出机型，首次连接时核验实际内存、SoC、系统版本及 ABI。
- 首版验收在用户真机上进行；模型文件准备完成后，图文推理与历史查看应能离线运行。
- LLaVA 基础要求独立完成；Qwen3 文本模型用于进阶，不承担图片理解。
- 采用官方预训练权重和部署示例；首版范围为推理部署、应用集成及实验分析。
- 导出端、C++ 运行时、Android AAR 与示例代码固定到经验证的版本组合；模型、tokenizer、预处理、对话模板成套管理。
- 手机端一次只加载一个大模型，切换前停止生成并释放旧实例。
- 性能指标先建立实测基线，文档没有要求固定的 tokens/s 或响应秒数。

## Review Focus

1. 模型与 tokenizer / 运行时不匹配：加载前检查清单，给出明确失败原因；由任务 1、2 验证。
2. 图片旋转、通道顺序和重复归一化：应用与参考脚本的同图输入保持一致；由任务 2、3 验证。
3. 长对话和大图造成内存增长：限制输入与上下文，超限有提示并可恢复；由任务 2、3 验证。
4. 停止生成、切后台、重复点击和切模型：串行管理推理状态，避免销毁仍在工作的实例；由任务 3、4 验证。
5. 重启后会话或图片引用丢失、实验样本或计时口径不一致：持久化数据可恢复，实验记录包含完整配置；由任务 3、5 验证。

## 1. 推荐路线及备选

| 路线 | 组成 | 适合情况 | 本项目选择 |
|---|---|---|---|
| 官方 Demo 二次开发 | Python + 官方 C++ 运行时 + Java Android 界面 | 快速完成课程项目，复用已存在的图片与聊天流程 | 推荐首版 |
| 加入 Rust 业务层 | Python + Android 界面 + Rust + C++ 运行时 | 需要跨平台复用业务逻辑，或明确以 Rust 工程实践为目标 | 基础版完成后再评估 |
| 自建 C++ Android 应用 | Python + NDK / C++，自行处理平台与界面集成 | 有现成的 C++ 移动界面工程可复用 | 当前没有现成工程，首版收益较小 |

官方 Android Demo 明确列出 LLaVA 1.5 的 XNNPACK 路径，并支持相册 / 拍照加文字输入。[官方 Demo](https://github.com/meta-pytorch/executorch-examples/blob/main/llm/android/LlamaDemo/README.md)

这决定了首版的加速策略：先复现 CPU 路径。QNN / NPU 是另一条需要设备、SDK、算子和导出适配的路线，作为可选性能研究，不进入五天关键路径。[Qualcomm 后端文档](https://docs.pytorch.org/executorch/stable/backends-qualcomm.html)

## 2. 你的三种语言如何分工

| 技术 | 具体责任 | 需要掌握的内容 |
|---|---|---|
| Python | 权重准备、模型参考推理、量化、导出 `.pte`、实验结果分析 | PyTorch 张量与 `nn.Module`、`torch.export`、tokenizer、TorchAO / PT2E、模型配置 |
| C++ | 手机运行时、模型生命周期、推理调用、必要的统计扩展 | C++17、CMake、交叉编译、内存所有权、线程、流式回调；优先读懂并复用官方 runner |
| Rust | 可选的模型清单校验、部署命令行工具、实验日志整理 | `serde`、错误处理、进程调用；已有 Python 脚本能完成时无需再实现一份 |
| Java / Kotlin | Android 页面、系统图片选择、文件访问、后台工作线程和生命周期 | 首版沿用官方 Java；需要理解平台接口，不要求同时引入 Kotlin 或重新搭建 UI 框架 |

ExecuTorch 的模型导出使用 Python，运行时提供 C++ 接口；Android AAR 已包含 Java 接口和 JNI 库。使用匹配的官方 AAR 时，不必为基本推理再写一套 JNI。[入门文档](https://docs.pytorch.org/executorch/stable/getting-started.html)、[Android 集成](https://docs.pytorch.org/executorch/stable/using-executorch-android.html)

Rust 可以调用 C++，也有社区项目 `executorch-rs`；它需要配套的 C++ 库，并有单独的版本兼容表。查阅时该表列出 Rust crate 0.12.x 对应 ExecuTorch 1.4.1，而官方最新 release 指向 1.5.1，不能假设可直接混用。[社区 Rust 绑定](https://github.com/barakugav/executorch-rs)、[ExecuTorch v1.5.1](https://github.com/pytorch/executorch/releases/tag/v1.5.1)

如果后续明确需要 Rust 手机业务层，可以通过小型 C ABI 或 `cxx` 封装 C++ runner，明确句柄、缓冲区所有权、错误与回调生命周期；这项工作另行估时。[cxx 文档](https://docs.rs/cxx/latest/cxx/)

## 3. 需要理解的核心技术

- **LLaVA：** 图片经过视觉编码器和投影模块形成模型可用的特征，与文字信息一起交给语言模型生成回答。排查回答异常时，要同时检查图片预处理、提示模板和 tokenizer。
- **ExecuTorch：** 在电脑上把可导出的 PyTorch 模型转换为端侧执行程序，手机用本地运行时执行。`.pte` 是部署产物，还可能需要独立权重文件、tokenizer 和处理配置。
- **XNNPACK：** 首版使用的 CPU 算子后端。它与 NPU 加速是不同的部署配置。
- **量化：** 降低权重或激活的数值精度，改变存储、计算与误差。`8da4w` 指动态 INT8 激活与 INT4 权重，不能把整套模型笼统描述为“全部 4 bit”。
- **KV cache：** 保存已经处理过的 token 对应状态，减少生成中的重复计算；上下文越长，缓存及相关工作内存可能越大。
- **NDK / CMake / JNI：** 分别承担 Android 原生工具链、C++ 构建、Java 与原生代码交互。只有需要修改运行时或自定义原生组件时，才扩展现有 JNI 边界。

以上流程可参照 [ExecuTorch 工作原理](https://docs.pytorch.org/executorch/stable/intro-how-it-works)、[量化与 LLM 导出](https://docs.pytorch.org/executorch/stable/llm/export-llm.html)、[Android NDK](https://developer.android.com/ndk/guides)。

```mermaid
flowchart LR
    A[电脑：Python 模型准备] --> B[量化与 ExecuTorch 导出]
    B --> C[模型文件与 tokenizer]
    C --> D[手机：ExecuTorch C++ / XNNPACK]
    E[Android 界面：图片与文字] -->|官方 AAR / JNI| D
    D -->|生成结果与统计| E
    E --> F[本地对话记录]
    D --> G[实验日志]
    G --> H[Python 分析与图表]
```

## 4. 环境与版本策略

本次只读检查发现开发电脑物理内存约 31.9GiB，显卡型号为 RTX 3070。尚未验证空闲内存、磁盘容量、WSL 配额、CUDA 或 Android 工具链。

LLaVA 官方导出说明建议主机至少 32GiB 内存、优选 64GiB。因此导出内存是本机需要最早验证的条件，不能根据手机配置直接推断电脑能够顺利完成导出。[LLaVA 导出说明](https://github.com/pytorch/executorch/blob/main/examples/models/llava/README.md)

推荐 Windows 运行 Android Studio，模型导出优先使用 Linux / WSL2 中的独立 Conda 环境，以便直接复用仓库脚本；也可采用已验证的 Windows 原生环境。当前官方支持 Windows，具体方案由首轮环境验证决定。[系统要求](https://docs.pytorch.org/executorch/stable/getting-started.html)

首个候选版本为 ExecuTorch v1.5.1；这只是调研选出的起点，尚未证明在本机和目标手机上兼容。先根据该 tag 自带的依赖固定信息建立环境，成功后记录实际 PyTorch、TorchAO、Transformers、Optimum、AAR、NDK、JDK 和 Demo commit。避免分别升级其中某一项。

ExecuTorch v1.5.1 中的 LLaVA 导出脚本本身配置了量化与多个导出方法，应作为复现基线；一般 LLM 导出器的量化开关不应直接假设可用于该脚本。[固定版本导出源码](https://github.com/pytorch/executorch/blob/v1.5.1/examples/models/llava/export_llava.py)

## 5. 五天开发安排

| 时间 | 工作 | 可检查的产物 |
|---|---|---|
| 第 1 天 | 验证开发环境、锁定候选版本、连接真机、编译官方 Demo、导出 LLaVA | 设备与版本清单、可安装 APK、导出日志与模型文件；最晚第 2 天上午完成导出 |
| 第 2 天 | 真机运行 LLaVA，核对图片预处理和提示模板，测试图文回答 | 基础功能 APK、10 张图片的测试记录、首轮耗时与内存数据 |
| 第 3 天 | 整理交互、流式输出、停止生成、历史记录和失败恢复 | 可演示的应用、重启恢复验证、异常流程记录 |
| 第 4 天 | 接入 Qwen3-0.6B，导出并部署两种量化配置 | 第二模型及两个量化产物、可切换的文本模式、配置与校验清单 |
| 第 5 天 | 跑固定实验、分析质量与性能、打包报告和演示 | 原始数据、对比图、报告、APK、构建与导出说明、演示视频 |
| 第 6–7 天 | 处理模型导出、运行时版本、手机内存和数据问题 | 修复与复测记录；主线顺利时可提前结束 |

第 1 天的 APK 构建验证可使用官方小模型测试；它只是环境检查，LLaVA 通过真机验证才算完成基础部署。

## 6. 任务与接口

项目当前只有需求文档。以下均为计划创建的文件，不代表已生成代码。首先以官方 Demo 的现有结构为准，避免整体重写应用。

| 路径 | 职责 |
|---|---|
| `docs/environment.md` | 设备、依赖、上游版本与复现命令 |
| `models/manifests/llava.json`、`qwen3-int8.json`、`qwen3-w4a8.json` | 模型及配套文件清单、哈希、精度和上下文参数 |
| `scripts/export_llava.py` | 包装固定版本的官方 LLaVA 导出流程 |
| `scripts/export_qwen3.py` | 导出并记录 Qwen3 两种量化配置 |
| `scripts/evaluate.py` | 汇总实际日志、质量评分与图表 |
| `android/` | 官方 Demo 二次开发，保留上游来源与修改说明 |
| `tests/cases/vision.jsonl`、`text.jsonl` | 固定功能测试与量化评估样本 |
| `results/` | 原始日志与评估结果 |
| `docs/report.md`、`docs/demo.md` | 实验报告和演示步骤 |

模型清单统一包含：`model_id`、`model_revision`、`executorch_version`、`backend`、`artifact_paths`、`sha256`、`tokenizer_path`、`chat_template`、`preprocessing_config`、`quantization`、`context_length`、`max_new_tokens`。其中 `quantization` 分别记录权重、激活、embedding、视觉模块与分组大小，适用项以实际导出配置填写。

实验记录统一包含：`run_id`、`case_id`、`model_manifest_hash`、`device_build`、`backend`、`threads`、`cold_start`、`load_ms`、`ttft_ms`、`decode_tokens_per_second`、`generated_tokens`、`sampled_peak_pss_mib`、`answer`、`score`、`error`。缺失指标记为 null，失败保留错误，均不能填成 0 冒充测量结果。

### 任务 1：验证环境与导出链路

**文件：** `docs/environment.md`、`scripts/export_llava.py`、`models/manifests/llava.json`。

**输入：** 需求 PDF、目标真机、官方固定版本源码及依赖信息。

**输出：** 可重建的环境记录，及符合统一清单格式的 LLaVA 部署文件。

- [ ] 用 `adb devices` 确认连接与授权；记录 Android 版本、ABI、物理内存、SoC 和页面大小。
- [ ] 核对主机可用内存与存储；若使用 WSL，检查分配上限。导出任务串行执行以控制峰值内存。
- [ ] 建立独立模型环境，锁定 ExecuTorch 和其配套依赖；编译并安装官方 Demo，完成小模型环境检查。
- [ ] 使用固定版本的官方 LLaVA 1.5 7B 路径导出，以示例的 768 token 上下文配置作为初始复现点；图片 token 也占上下文，不把 768 当作纯文字配额。
- [ ] 运行该版本提供的模型验证工具，保存退出状态、输入输出和日志；生成各产物哈希与清单。
- [ ] 检查清单与实际文件一致，记录完整导出命令和上游版本。

**通过条件：** 模型导出与验证成功；Demo 可启动；所有配套文件与版本可追溯。

**时间边界：** 若前半天发现依赖冲突，先统一版本。若因内存连续失败，安排可用的更大内存主机完成导出，或使用已核验版本的预导出模型先推进应用；课程中的量化任务仍须自行生成并验证。

### 任务 2：完成 LLaVA 真机图文问答

**文件：** `android/`、`tests/cases/vision.jsonl`、`results/llava-smoke/`。

**输入：** 任务 1 的模型清单与 APK。

**输出：** 真机离线图文问答流程，以及可重复执行的图像测试样本。

- [ ] 按模型清单导入文件，使用应用可访问的存储位置，验证复制完整性。
- [ ] 运行同一图片、同一问题的参考端和手机端推理，核对图像尺寸、EXIF 旋转、RGB / 张量布局、归一化与模板。
- [ ] 整理 10 张图片，每张 2 个问题，覆盖主体、颜色、数量与空间关系；保存原始回答并人工核对。
- [ ] 模型准备完毕后断网复测；记录载入时间、首 token 时间和内存。
- [ ] 验证更换图片、新建会话、长输入的处理，避免上一张图或上一会话状态泄漏。

**通过条件：** 20 次功能请求均能正常结束并保留结果；清晰的基础图片问答至少 16/20 符合预先写出的答案要点。后者是本计划自设的小样本回归目标，不是文档原有指标，也不代表标准基准成绩。

### 任务 3：应用交互与本地历史

**文件：** `android/` 内现有聊天、设置、存储及测试位置。

**输入：** 任务 2 的推理流程与模型清单。

**输出：** 聊天页、模型设置、历史列表和持久化会话。

- [ ] 保留官方推理工作线程与回调路径，增加清楚的加载、生成、停止、失败和空闲状态；实际 API 以锁定版本为准。
- [ ] 实现图片预览、流式文字、停止按钮及新建会话，避免主线程等待推理。
- [ ] 优先复用 Demo 已有历史功能；不足时在应用私有目录持久化会话 JSON 与必要图片副本，使用临时文件写入后原子替换。
- [ ] 保存会话 ID、时间、模型配置、消息与图片引用；恢复历史时重新构造受上下文长度约束的输入，磁盘历史与 KV cache 分别处理。
- [ ] 验证停止后再次发送、连续点击、切后台再回来、进程重启、缺失模型与图片访问失败。

**通过条件：** 界面保持可操作；停止后能继续对话；重启可恢复会话；异常不会导致应用持续不可用。

### 任务 4：第二模型与量化配置

**文件：** `scripts/export_qwen3.py`、`models/manifests/qwen3-int8.json`、`models/manifests/qwen3-w4a8.json`、`android/`。

**输入：** 已锁定运行时，Qwen3-0.6B 的同一 checkpoint revision。

**输出：** 同一模型的两个可在手机执行的量化配置与模型切换流程。

- [ ] 复现官方 Qwen3-0.6B 导出路径，固定 tokenizer、对话模板和上下文参数。
- [ ] 导出 INT8 权重方案与 W4A8 方案，记录激活精度、分组大小、embedding 和实际使用的算子后端。
- [ ] 两套文件分别在真机完成相同 5 个冒烟问题；一次仅加载一个实例。
- [ ] 为 Qwen3 提供文字模式，明确图片问题使用 LLaVA；切模型后清空旧 KV cache，并记录会话所用模型。
- [ ] 验证从生成中停止再切模型、反复切换及加载失败恢复。

**通过条件：** 两种量化产物分别通过手机执行；清单证明只有有意设计的配置不同。

官方提供 Qwen3-0.6B、1.7B、4B 的路径，本计划选择 0.6B 缩短下载、导出和实验时间。[Qwen3 示例](https://github.com/pytorch/executorch/blob/v1.5.1/examples/models/qwen3/README.md)

**评分解释：** 原需求未指定量化比较必须基于 LLaVA。这里按文字要求，将 LLaVA 用于多模态基础功能，将 Qwen3 用于其他模型及量化实验。教师若要求量化实验也必须针对 LLaVA，则在任务 2 后增加 LLaVA 导出参数化及内存验证，重新估算排期；Qwen3 数据不能冒充 LLaVA 实验。

### 任务 5：量化实验与交付

**文件：** `tests/cases/text.jsonl`、`scripts/evaluate.py`、`results/`、`docs/report.md`、`docs/demo.md`。

**输入：** 两种 Qwen3 量化部署文件、LLaVA 功能测试、统一实验记录。

**输出：** 可核查的原始数据、图表、实验结论和课程演示包。

- [ ] 固定 30 个文本问题与评分要点：10 个基础知识、10 个简单算术、10 个指令遵循；答案由人工核验后冻结。
- [ ] 两种量化配置保持同一 checkpoint、tokenizer、模板、设备、线程数、上下文上限和输出上限；温度设为 0，支持时固定 seed；推理 / thinking 模式保持一致。每个样本和重复轮次开始前清空 KV cache，再输入相同内容，避免历史污染测量。
- [ ] 每种配置单独测冷启动；性能问题各先预热 1 次，再测 3 次，交替配置测试并保持相近温度状态，避免顺序和热降频偏差。
- [ ] 定义应用端 TTFT 为提交请求到收到首个输出 token 的时间；载入单独计时；记录 decode tokens/s、实际输出长度、文件总大小和采样峰值 PSS。
- [ ] 根据同一评分规则逐题记录质量，展示总分和退化案例；不使用单次回答或主观印象代替比较。
- [ ] 若两配置同时改变权重与激活精度，结论写为“量化方案比较”。只有控制其他配置一致时，才把差异归因于某一个精度变化。
- [ ] 检查统计脚本对缺失数据、失败运行和零输出的处理，确认不会把失败排除后伪造成功率。
- [ ] 生成对比图与报告，附测试样本、完整配置、原始输出、限制说明和复现命令。
- [ ] 打包 APK、模型清单、获取 / 导出说明和演示步骤；在真机走完安装、模型准备、断网、图片问答、历史恢复与模型切换。

**通过条件：** 两配置均有真实手机数据；每张图可追溯到原始记录；演示覆盖基础功能和已完成的加分项。

## 7. 如何利用 AI 缩短开发

- AI 承担：整理依赖、包装导出脚本、适配 Demo、补充日志与持久化、编写结果分析脚本、协助定位构建错误、整理报告初稿。
- 每个阶段以可运行结果推进：导出成功、真机回答、可恢复会话、两套量化部署、真实实验数据。
- 开发者负责：设备连接与授权、确认真实输出、核对测试答案、解释量化结论，以及课程演示。
- 模型下载、构建、导出和真机测量按实际耗时排期；失败优先定位版本、资源和输入一致性。

## 8. 学习顺序与完成定义

建议边做边学：先读 LLaVA 示例并理解模型文件；再看 Android Demo 如何调用 C++ runner；然后理解预处理、tokenizer、KV cache 与流式生成；最后完成量化和实验分析。Rust FFI 放在有明确复用需求时学习。

完成时应交付：可安装的 Android 应用、可复现的 LLaVA 部署流程、图文功能演示、额外模型与两个量化产物、真实对比实验、对话记录和交互改进，以及报告和构建说明。最终评分由教师按照验收口径确定。
