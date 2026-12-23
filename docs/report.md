# 基于 ExecuTorch 的多模态大模型手机部署：阶段报告草稿

本文是报告资料框架和已验证事实的索引，不代表课程项目已经完成。后续实测数据须从 run 原始记录整理。

## 1. 课题目标

以 LLaVA 图像理解、视觉问答和多模态交互为基础，学习模型准备、量化、端侧推理与手机应用集成。基础要求 70 分；其他模型、不同精度部署、量化影响分析、交互和对话记录属于进阶项目，进阶最多计 30 分。

## 2. 技术路线与当前实现

| 层次 | 技术 | 当前状态 |
|---|---|---|
| 模型与实验工具 | Python、PyTorch、Transformers、ExecuTorch | 已跑通完整 LLaVA 7B CUDA NF4 参考推理及 CPU ExecuTorch 图文问答 |
| 资源监督与记录 | Python、psutil、Windows Job Object | 已实现并用小型进程验证 |
| 应用业务与 UI | Rust、Tauri、React/TypeScript | Windows UI 已通过受监督 Python 桥接真实模型，支持流式文本、进度、取消与有界历史；浏览器为演示；Android 已接入 Rust/C++，待真机验证 |
| 端侧推理 | ExecuTorch C++ / XNNPACK | Windows 完整原生问答通过（Python 调度）；独立 C++/Rust 小模型验证通过，手机 7B 执行待验证 |
| Android 集成 | Tauri Android、Gradle、临时 QA 签名 | ARM64 release 模型接入包已通过静态验证；真机问答、内存与性能待完成 |

## 3. 实验环境

项目在 E 盘英文路径下开发。主机约 32GiB 内存、10 核 20 线程、RTX 3070 8GiB 显存。第一阶段保护其他训练，使用 CPU 单线程；用户确认训练结束后，提高至 6 个逻辑 CPU，并为 NF4 参考推理启用 GPU。CPU 导出与 GPU 推理环境分别锁定在 `requirements/windows.lock.txt`、`requirements/windows-gpu.lock.txt`，其他应用保持运行。

## 4. 模型来源与复现

模型采用 LLaVA 视觉指令微调路线[1–2]，权重为 `llava-hf/llava-1.5-7b-hf`[3]。原始下载共 16 个相关文件、14,131,146,106 字节；3 个权重分片的 SHA256 和 686 个张量的分片索引已验证。

下载 revision 与官方导出示例 revision 不同，但三个权重分片哈希相同。因此使用硬链接复用权重，仅对齐小配置、tokenizer 与预处理文件。对应清单：

- `models/manifests/llava-source.json`
- `models/manifests/llava-compatibility.json`
- `models/manifests/llava-export-source.json`

准备过程中不重复读取 14GB 权重做全量哈希，以降低对既有训练的磁盘干扰；会检查已有验证清单、文件大小、recipe 哈希及硬链接身份。该方法不能被写成“本轮重新完成了全量哈希”。

## 5. 实现中的问题与处理

1. **路径与环境迁移：** 将代码、模型、SDK/NDK 和专用缓存迁至 E 盘英文目录，重建 Python 虚拟环境并复测。
2. **模型版本对齐：** 固定导出 recipe，小配置单独校验，大权重按已验证哈希复用。
3. **保护并行训练：** 两次资源预检、GPU 隔离、CPU 限额、Job Object 进程树约束、单任务锁以及结构化暂缓记录。
4. **进程树内存统计：** Windows 虚拟环境存在启动器和实际 Python 子进程，已修正为统计整个本项目进程树的采样 RSS。
5. **导出适配：** 对 Transformers 的模块路径差异增加只读转发属性，并验证状态字典没有重复权重键。
6. **预处理一致性：** 统一 EXIF/RGB/336×336 中心裁剪，避免奇数尺寸违反导出约束，并用小模型验证两条路径的像素归一化结果。

## 6. 已完成的实验类别

第一阶段环境、预处理、资源和小型模型结果见 `docs/experiments/2026-09-30-foundation.json`。第二阶段完成真实 7B NF4 图文回答：

| 项目 | 单次实测 |
|---|---|
| 图片与问题 | 官方湖面栈桥示例；Describe the image in one short sentence. |
| 回答 | A pier extends out into a lake, with mountains in the background. |
| 量化 | 文本 Linear 224 层使用 NF4 双重量化；视觉与投影保留 FP16 |
| 模型载入 | 46.12 秒 |
| 首 token 延迟 | 1.642 秒 |
| 生成总耗时 | 2.683 秒，15 token（含 EOS） |
| 解码速度 | 13.45 token/秒（首 token 后统计） |
| 显存峰值 allocated / reserved | 4,831 / 4,996 MiB |
| 进程树采样 RSS / Job 提交峰值 | 1,855 / 9,191 MiB |

肉眼核对回答与图中主体相符，但单张图片不能当作正式准确率。此前两个 CPU INT8 完整加载尝试均失败，已保存日志；没有将其填作成功或纳入可比速度。

视觉分支单独导出与验证结果如下，全部使用同一张规范化图片。静态 INT8 候选用单图校准；动态 INT8 使用逐 token 激活尺度，不需要静态校准；FP32 为不量化控制组。

| 方案 | 原生与 FP32 特征余弦相似度 | 原生验证结论 |
|---|---|---|
| 全局静态 INT8 | 约 0.4321 | 失败，原生与量化 PyTorch 也不一致 |
| Linear 动态 INT8 | 约 0.9328 | 失败，原生与量化 PyTorch 最大差约 11.58 |
| FP32 | 0.999999999792 | 在浮点容差及整体相对误差约束下通过 |

FP32 视觉模型包含 324,487,168 个参数（导出前），产物 1,256,249,216 字节，约 1.17GiB。输出形状 `[1,576,4096]`，原生相对 L2 误差 `2.044584e-5`（约 0.002%）、RMSE `1.851371e-5`，最大绝对差约 0.00130。整次任务约 104 秒，Job 提交内存峰值约 6.73GiB。

初始 FP32 逐元素阈值过紧，约 0.1% 元素超限。依据浮点控制组，将 FP32 阈值设为 `atol=0.002, rtol=0.001`，同时要求整体相对 L2 ≤0.001；INT8 阈值没有放宽。阈值制定和验证使用同一图片，尚缺独立验证集，不能视作正式泛化质量证明。长向量统计改为双精度，修复了旧记录中余弦值略大于 1 的数值问题。

证据见 `docs/experiments/2026-09-30-inference.json`、`docs/experiments/2026-09-30-vision.json` 与 `models/manifests/llava-vision-fp32.json`。完整测试集 55 项通过；1 条上游 ExperimentalWarning 保留在日志中。

小型随机模型的正确性检查不能代表 LLaVA 7B 的图像理解质量；资源估算不能代表实际模型峰值；被暂缓的运行不能产生回答或推理速度数据。

### 完整 CPU 原生问答

为适应本机内存，文本分为 embedding、32 个解码层和最终 norm/output，共 34 个 `.pte`。每个新组件单独加载、量化、导出，并与其量化 eager 参考进行预填充、连续解码、重启及最大块长比较。全部组件通过相对 L2 ≤0.001 的一致性检查，最差值为 0.0009514；最后进行全量文件哈希、来源与接口校验，再组合为完整模型包。

文本 Linear 共 225 个：212 个为 8da4w/group128/BF16 scale；11 个 down projection 和 2 个 attention 输出投影为 FP32。词嵌入与视觉分支保留 FP32。因此应称为混合精度方案，不能写成“所有权重均为 4 bit”。文本产物 6,226,271,488 字节，加视觉后共 7,482,520,704 字节（约 6.97GiB）；其中还包含程序与缓存初始化数据，不单是量化权重。

首个端到端运行 `20260930T023312878320Z-infer-native-2937a5` 的实测如下：

| 项目 | Windows CPU 单次实测 |
|---|---|
| 图片与问题 | 同一湖面栈桥图；Describe the image in one short sentence. |
| 回答 | A pier overlooking a lake with mountains in the background. |
| 输入 / 生成 token | 626 / 13（生成包含 EOS） |
| 线程与上下文 | 6 个逻辑 CPU，低于正常优先级；上下文 768，预填充块 32 |
| 视觉模块加载 / 执行 | 0.917 / 2.177 秒 |
| 文本校验与加载 | 25.045 秒 |
| 文本预填充 | 66.276 秒 |
| 首 token（含初始化与加载） | 106.928 秒，从原生推理函数入口计时 |
| 文本生成总时间（含预填充） | 78.627 秒 |
| 首 token 后解码速度 | 0.972 token/秒 |
| 进程树采样 RSS / Job 提交峰值 | 8,125 / 8,248 MiB |
| 完整受监督任务耗时 | 122.203 秒（还含启动、预检和收尾） |

观察规范化图片可核对回答中的栈桥、湖面、远山，与前面的 GPU NF4 描述在主体上相符。两种路径的硬件、量化方法和计时范围不同，不能直接用首 token 数值计算加速比。当前延迟较长，后续需要优化加载、缓存复制和手机后端；本机结果不能代表小米手机速度。

第二次运行 `20260930T023622758535Z-infer-native-752d0d` 使用同一图，问题为 `What material is the pier made of? Answer briefly.`，回答 `Wood`，与可见木板相符。该次输入 628 token，生成 2 token（含 EOS）；函数入口至首 token 108.775 秒，Job 提交峰值 8,251MiB。两次均使用新进程、重新加载模型；这不是完整实模的同会话缓存重置试验，也不是两个独立图片样本。第二次只有一个首 token 后步骤（EOS），其速度不作为可靠吞吐统计；正文性能表采用第一条较长输出。

导出中定位了两类问题：XNNPACK 的分组尺度存为 BF16，需要与参考量化格式对齐；微小浮点差异经过动态量化边界后会逐步放大，个别层需保留局部 FP32 投影。相同输入下的单个 Linear 对照、整层边界诊断、失败记录与恢复后的结果均已保存。相关图表由脚本重现：

- `docs/figures/text-scale-consistency.png/.svg`
- `docs/figures/text-rounding-diagnosis.png/.svg`

完整组件证据见 `docs/experiments/2026-09-30-text-bundle.json`，推理证据见 `docs/experiments/2026-09-30-native-llava.json`。最新功能回归共 82 项通过（77.02 秒，12 条上游警告）。这些随机隐状态和单图功能检查不等于正式量化质量评估。

## 7. 界面进展与待完成的正式实验

### 首轮界面的已验证结果（v0.2.0 历史基线）

Tauri 2.12.0 桌面 UI 位于 `apps/chat`，使用 Rust 原生宿主和 React/TypeScript。聊天组件支持桌面侧栏和手机抽屉、图片输入/预览、逐段显示/停止、本地 IndexedDB 历史、搜索/重命名/删除、文字导出、主题和字号设置。桌面手机预览提供 360/393/430 CSS 像素宽度与软键盘占位，共用会话状态；并非安卓模拟器或真机测试。

前端 7 项单元测试和 8 项端到端用例通过；Windows 原生构建成功，并在实际 WebView2 的 `http://tauri.localhost` 页面验证 Rust 命令、图片、发送/停止、刷新恢复、Markdown 落盘、主题及手机键盘预览。原生应用数据位于 E 盘，测试过程没有启动模型。

独立审查发现确认框切换焦点丢失和生成期间菜单快照导致导出不完整，均通过失败回归定位并修复；另修复流式更新不断重置保存计时导致生成中刷新丢记录的问题。完整记录、截图和边界见 `docs/ui-development.md` 与 `docs/experiments/2026-09-30-ui.json`。

首轮 UI 回复来自固定文本，不将任意上传图片描述为已经识别。根据用户对文案冗余与视觉效果的反馈，后续通过本机 Claude Code 按 Opus 5 参数请求改版，移除口号、重复提示与装饰标签，重排空白页、输入框及手机布局；主界面只保留一处“演示”，模型设置中保留必要说明。实际回传模型标识为 `claude-opus-5-glm`，与请求参数和 CLI 归一化名称分开记录，底层模型映射未独立认证。见 `docs/ui-refinement.md`。这些记录本身不能证明真实模型接入或手机部署。

### 桌面模型接口与 release QA APK（v0.3.0）

按用户确认的范围，桌面端通过 Rust command/Channel 启动固定 Python 监督器，模型计算仍由 ExecuTorch/XNNPACK C++ runtime 执行。新增阶段进度、完整文本快照、纯文字、图片追问和有界历史；并未因此完成独立 C++ SDK 应用。

请求具有唯一 ID，旧事件不写入新会话。取消、窗口退出和重载会终止本请求的受控进程树；父进程检查同时使用 PID 和创建时间。终止事件在 Python 监督器退出后送达，避免下一次请求与上一次清理冲突。取消失败仍保留控制入口；回归测试同时修复了停止按钮切回发送后可能误发草稿的问题。

Android 交付 `llava-chat-0.3.0-qa-arm64-release.apk`，大小 7,993,605 字节；包名 `dev.llava.localchat.qa`。Rust release 和 Gradle arm64Release 构建、非 debuggable、v2/v3 临时 QA 签名、ARM64、ZIP/ELF 16KB 对齐及本次原生库哈希对照均通过。QA 证书为 RSA3072，90 天有效期，私钥和 DPAPI 保护的密码未提交。APK 只测试界面和交互，不含模型权重和手机推理。ADB 为 0 台设备，未验证真机安装/运行。

代码、构建和验证方法见 `desktop-inference.md`、`android-qa.md`，验收身份与原始 run 索引见 `docs/experiments/2026-09-30-desktop-inference.json`。

真实 UI 实测的三个成功 run 如下。均由独立受监督进程重新加载模型；首 token 计时沿用原生函数入口口径，不含监督器预检和进程启动。

| 场景 | 回答 | 首 token / 总耗时 | Job 提交峰值 |
|---|---|---|---|
| 纯文字 2+2 | 2+2 is equal to 4. | 40.204 / 53.750 秒 | 8245MiB |
| 单图描述 | A pier overlooking a lake with mountains in the background. | 107.611 / 123.359 秒 | 8248MiB |
| 同图追问材质 | Wood | 111.224 / 115.063 秒 | 8252MiB |

追问使用了 1 组已完成的真实历史，输入 659 token；UI 观察到共 21 次非空流式文字变化，重载后真实回答仍保留。文字问题的答案正确，但没有严格按提示“只回答数字”；这些用例不是模型准确率或指令遵循基准。图片描述的解码速度约 0.923 token/秒，追问只生成 2 token（含 EOS），不将其短输出速度作为吞吐结论。

加载中取消约 153ms；刷新、换会话和直接结束本测试父进程后，分别约 192/149/217ms 确认监督器与 worker 均退出。超出上下文预算的输入显示明确错误。上述时长是单次观察，不是可靠性或时延保证。最终 90 项 Python、3 项 Rust、9 项前端单元、11 项浏览器回归及原生 UI/模型/生命周期验收通过；收尾 Python 桥接子集另有 17 项通过。

| 实验 | 必须保留的证据 | 当前状态 |
|---|---|---|
| LLaVA 真实图文回答 | 输入、模板、版本、回答、载入时间与资源记录 | NF4 单图已验证；正式数据集待测 |
| ExecuTorch 量化导出 | 导出命令、配置、日志、产物哈希 | FP32 视觉与 34 个混合精度文本组件通过；视觉 INT8 候选失败 |
| 参考模型与部署模型比较 | 同一规范化图片与提示词、原始输出和评价规则 | 已有单图视觉特征与完整问答对照；正式数据集待测 |
| 小米真机部署 | 设备信息、离线演示、崩溃/恢复记录 | 待运行 |
| 不同量化方案比较 | 固定条件、重复测量、质量分数与退化案例 | 已有单图失败对照，正式数据集待测 |
| UI 与历史记录 | 操作步骤、截图、保存恢复记录 | Windows UI、本地历史与真实模型接口已实现；Android release QA 静态验证通过，真机生命周期待验证 |

### 移动安全区与键盘适配（v0.3.1）

针对全面屏遮挡和键盘出现后内容越界的反馈，在Android原生容器处理系统栏、挖孔和输入法占用的联合边距，并向WebView传递已置零的边距以避免双重计算。网页根容器跟随实际可见高度，消息区独立滚动；短屏时压缩输入区排列，保留发送、附件移除和内部草稿滚动。

浏览器回归先复现顶部44px安全区未应用、输入框超出可见区及短屏附件输入越界，再验证修复；同时补充缩放后旋转和提示条安全区检查。最终9项单元、15项端到端和Windows原生UI验收通过。0.3.1/3001 ARM64 release APK沿用原QA签名，构建、manifest、签名和对齐检查通过。当前仍没有Android真机或模拟器，仿真边界检查不能替代真实输入法、系统动画及厂商WebView测试。完整证据见`docs/experiments/2026-09-30-mobile-viewport.json`。

### 渲染与动效（v0.3.2）

在保留已有布局的基础上，将聊天区域与草稿状态分离，按消息引用缓存组件，把Markdown渲染器定义固定在模块级，避免输入过程中重复解析历史及卸载重建表格；滚动写入按动画帧合并，侧栏正文仅在搜索时处理。新增侧栏、弹窗、按钮状态、消息及提示条的140–220ms过渡，并支持减少动效设置；退出快照不可点击，快速重开重新建立焦点。

本机Chrome152开发构建中，40轮/80条消息/40个表格的相同样本执行24次草稿更新，中位更新窗口由104.3ms降至13.9ms，累计ScriptDuration由2683.4ms降至147.0ms。更新窗口包含等待两个动画帧，不是纯React耗时；这是一次开发环境观测，不能视为手机帧率。9项单元、18项端到端及类型/前端构建通过。原始基准、动效边界和产物身份见`docs/rendering-motion.md`及对应实验JSON。

### 增量历史保存（v0.3.3）

继续定位到自动保存的主线程开销：旧实现每次写入完整聊天状态，包含未变化的历史图片。新实现将轻量索引、会话、消息与图片分成IndexedDB记录，按已提交对象引用更新，使用同一事务保证引用及图片一致；旧快照在首次成功保存时原子迁移，失败回滚保留旧记录。

本机隔离Chrome中，64个带图会话连续进行12次草稿保存，中位保存耗时22.5→0.4ms，总耗时277.7→5.0ms，同步put调用139.0→0.1ms；旧图片重复提交量由130,748,928个字符降至0。这里的字符数是API载荷而非物理磁盘写入量，保存耗时包含事务完成和探针。该单次测试不代表Android设备表现；启动仍读取完整历史。本轮另覆盖迁移、配额失败回滚、排队保存、引用回收和旧连接阻塞恢复。详见`docs/incremental-storage.md`与对应实验JSON。

## 8. 当前限制

既有训练已完成。GPU NF4 参考和 CPU ExecuTorch 完整图文问答都已实测；完整官方一次性导出转 FP32 的内存需求仍高于现有余量，因此采用分组件导出。Tauri Windows 已接入真实模型，Android 的独立 C++/Rust 桥接与 release 构建已完成；手机 7B 问答、性能与正式图集仍未验证。产品每次桌面请求仍重新加载模型；v0.5.0已将按层加载、必要状态快照和请求内部分权重常驻接入Android产品，并增加Qwen3.5-0.8B可选；尚未实现跨请求常驻。检查时 ADB 列表为空，本机没有雷电模拟器，不能将 release APK 构建成功或桌面手机预览写成真机部署成功。

资源保护降低干扰，但没有比较其他应用的吞吐变化，不能据此声称性能绝对没有影响。已确认的事实是没有修改其他应用的进程、优先级或配置；第一阶段只读观察到训练在推进，本阶段经用户确认和状态核对后才启用 GPU。

## Android 原生接入与无设备验证（v0.4.0）

按用户确认“暂无设备，先完成接入和构建”，编译与导出 wheel 一致的 ExecuTorch 1.5.1 源码运行时。Android 使用 Tauri/Rust → C ABI → C++ Module/XNNPACK，Kotlin 处理系统文件夹选择、流式哈希导入及生命周期；手机不依赖 Python。APK 和约 6.97 GiB 的 45 文件模型目录分开交付。导入的文件列表与哈希来自 APK 内固定清单，验证成功后发布到应用私有目录；失败/取消保留旧模型并清理暂存。

跨语言验证发现原始 tokenizer.json 的 legacy normalizer 会在图片标记后多产生空格 token，按 Transformers 5 的非 legacy LlamaTokenizer 配置修复。4 组提示的完整 token 数组与 Python 一致；8 组图像的中心裁剪 RGB 与归一化 FP32 字节一致。宿主独立 C++ DLL/Rust 小型随机 LLaVA 完成 CLIP 视觉、576 图像 token 拼接、2 层量化文本、分块预填充、KV 贪心解码、数值对照及取消后重载。随机小模型只能验证计算链路，不能作为回答准确率依据。

6 项 Kotlin JVM 导入事务测试、9 项前端单元、28 项浏览器 E2E、3 项 Tauri Rust 测试、2 项 mobile-core Rust 测试与 Windows WebView2 回归通过。ARM64 release 0.4.0/4000 使用原临时 QA 签名，验证 APK/3 个原生库来源、动态依赖及 16 KiB 对齐。构建与开发日志记录在 `docs/android-inference.md`、`docs/android-qa.md` 和 `docs/experiments/2026-09-30-android-inference.json`。

初始 Android 资源策略为 CPU 4 线程、启动可用内存至少 10 GiB、操作边界保留 1 GiB，属于待真机校准的保护值。取消发生在加载/层/块/token 边界，不能打断正在执行的单个算子。当前没有 Android 安装、SAF 交互、7B 问答、峰值内存、温度或延迟实测；这些均列为下一阶段验收项。


## 小型多模态候选模型验证：Qwen3.5-0.8B

为降低手机部署资源压力，增加官方 Qwen3.5-0.8B 的独立验证。固定版本的原始文件约1.77GB，存储参数约0.873B（含视觉和MTP）；它不是LLaVA的小参数版本，也没有替代课题指定的LLaVA验收。独立CPU环境完成中文文字、图像描述、带历史材质追问和同题红蓝图对照。六项仅为功能样本；中文离线运行解释存在措辞过于绝对的问题，不能据关键词通过宣称整体语言准确率。

本机i9-10900F限制6线程，FP32参考模型加载约2.74秒，已加载后的栈桥图首token约1.21秒、解码6.72 token/秒，进程组峰值提交约4.50GiB。该计时与此前LLaVA冷启动范围不同，不能直接计算相对加速比，亦不能外推手机表现。

ExecuTorch整模型导出发生原生追踪崩溃，保留失败数据；改以分组件验证可定位到具体计算问题。固定图像grid、等价展开patch投影/注意力、保留GELU的tanh近似，以及避开未注册的DeltaNet专用算子后，视觉组件与两类代表性文本层通过原生数值检查和C++ C ABI执行。文本包含每层37个位置/重置样本，最大绝对误差约1.85e-6；视觉单图最大误差约3.61e-5。

以上是早期组件阶段的证据，当时尚未完成全24层原生图文生成；后续v0.5.0完成情况见下文，额外低比特量化与真机测试仍待开展。详细结果和可复现流程见 `docs/qwen-validation.md`；原始记录见 `docs/experiments/2026-10-01-qwen-validation.json`。


## LLaVA 按层驻留的内存与延迟折中

为响应内存需求，研究公开的闪存推理/权重卸载方案，并实现不改变当前量化权重的C++实验接口。计算时仅加载当前层，模块销毁前保存其计划内存，重载后恢复KV等状态；预填充采用层优先顺序，解码按token遍历全部层。该实现属于稠密模型分层驻留，未采用论文中的神经元预测或稀疏模型改造。

同一张公共图片、626输入token、6输出token的本机A/B中，两个模式首步完整logits逐位相同，生成token一致。RSS峰值从7.91GiB降至3.40GiB，Windows Job峰值提交从8.03GiB降至3.48GiB；解码从1.02 token/s降至0.070 token/s，约14.2秒/token。首token均约97秒。单层驻留证明可以降低内存，但反复加载/初始化使交互速度明显下降，不能仅用内存指标宣称整体性能提升。

剩余计划状态约2.53GiB，真正FP32 KV按架构计算约0.75GiB，因此仅KV持久保存与共享临时区是后续方向；文件后备打包权重缓存、部分层常驻和更合适的量化可能进一步改善折中。没有清系统页缓存，不把调度文件大小当物理I/O；没有Android设备实测或产品模式切换。论文适用范围、实验数据与复现见 `docs/llava-layer-streaming.md` 及对应实验JSON。



## 仅KV快照、共享工作区与混合驻留（后续优化）

从固定PTE程序头提取初始化的K/V区域，并核对模型哈希、程序头哈希、布局、精度和尺寸。32层持久状态由2.53GiB降到0.75GiB，共用81.09MiB工作区；只保存KV，不降低KV精度。C++模块保留工作区的共享所有权，范围校验在任何恢复写入前完成。初始测试发现PTE内部buffer编号从1开始而运行库API从0开始，修正后通过跨层交错、重置和生命周期测试。

相同真实7B、同图626输入/6输出token下，仅KV的compact模式峰值RSS为1.69GiB、峰值提交1.85GiB，解码0.073 token/s；相比前版3.40GiB的全状态流式，进一步减少约50%的进程RSS。hybrid按实测加载成本与PTE大小选择18个常驻模块，在2048MiB PTE预算下测得3.39GiB峰值RSS、3.41GiB峰值提交与0.143 token/s。在近似内存下，这个短样本吞吐约为前版的2.04倍，但仍约7秒/token，不能称为已经流畅。

两种新模式与原始全驻留的首步完整logits逐位一致，6个token ID相同。33项状态布局/资源回归、旧快照API、Rust原生小模型以及Windows/Android运行库编译通过。系统页缓存未控制，PTE驻留预算也不是RSS硬限；当前仍是实验模式，未构建新APK或执行真机测试。完整记录见 `docs/llava-compact-state.md` 和 `docs/experiments/2026-10-01-compact-state.json`。

## Android多模型与完整千问交付（v0.5.0）

将前述resident/compact/hybrid调度移植到APK同源Rust核心，提供LLaVA与Qwen3.5模型选择及标准/省内存/平衡模式。三者均基于ExecuTorch CPU[4]；“后端选择”目前指不同驻留策略，未实现GPU/NPU。Kotlin导入器只接受APK中白名单清单；Rust活动任务锁同时约束导入、生成和模式切换，任务开始后使用不可变的选择快照。释放工作区/状态后才允许新任务。

Qwen3.5-0.8B[14]的24层FP32组件全部导出，并接入固定320×320视觉图。为避免绑定词嵌入在两个FP32程序中重复占用约2GB，保留一份原始BF16矩阵的只读映射，输入按行读取、输出头按需展开并FP32累加；这项工程优化未引入新的权重量化。图片使用100个视觉token、三轴交错mRoPE，缓存位置单独传递；512上下文、64输出token、关闭thinking，不包含MTP/视频。运行文件共2,946,351,007字节，模型目录和带许可证的校验ZIP放入dist，独立于约21.74MB的QA签名APK。

完整原生与官方FP32对照覆盖计算题、栈桥图、红蓝颜色及重载，首步完整logits最大相对L2约1.05e-5、最大绝对误差1.23e-4；到EOS或12-token上限的greedy token全部相同。随后APK同源Rust/C++的三种模式均通过四组问答、tokenizer/像素/mRoPE核对与取消后重启。此为有限功能回归，不是正式准确率或真机测试。

| 千问模式 | Windows进程树RSS峰值 | Job提交峰值 | 栈桥图后续解码 |
| --- | ---: | ---: | ---: |
| 标准 | 2768MiB | 2260MiB | 4.07 token/s |
| 平衡 | 1796MiB | 1245MiB | 1.05 token/s |
| 省内存 | 832MiB | 562MiB | 0.625 token/s |

RSS包含监督器的自有进程树，文件映射页与提交内存口径不同；并行构建、系统页缓存和首次加载条件未严格控制，不能将上述速度作为正式加速比，也不能外推小米手机。千问线性层需保存卷积与递归状态，完整注意力层保存KV；不能直接沿用LLaVA“两份KV”的布局假设。v0.5.0 ARM64 release、临时QA签名及16KiB ZIP/ELF检查通过；真机安装、SAF、实际内存、温度和延迟仍是下一阶段。实现、复现与完整证据分别见`docs/mobile-backends.md`和`docs/experiments/2026-10-01-mobile-backends.json`。论文方案适用边界仍按下节[7–13]讨论。

## 7B省内存模式准入调整（v0.5.1）

按用户要求，将LLaVA compact的系统可用内存启动门槛从4GiB调低到2GiB，并同步把运行停止阈值从1GiB降至512MiB。仅下调启动门槛会使原有运行余量检查在加载过程中提前停止，因此两项配套调整。参考前轮Windows同源Rust/C++的1408.64MiB RSS实测，但本次没有改变模型计算，也没有新增内存下降的实测结论。

保护继续使用操作边界的`MemAvailable`检查、错误退出后的RAII释放、单任务锁及后台取消；没有额外监控线程。单个原生算子内部仍可能出现尚未采样的峰值，Android系统也可能先行回收进程。release QA包沿用模型清单和签名身份；目前无真机测试。详见`docs/android-memory-guard.md`与对应实验JSON。

## 可观测的运行过程与千问准入调整（v0.6.0）

千问compact的启动要求由3GiB降为1.5GiB可用内存，运行停止阈值由1GiB改为512MiB；这项准入调整不改变模型计算或权重。新增运行状态面板，将模型文件大小、主进程常驻内存和系统可用内存明确区分。

内存通过`/proc/self/status`的VmRSS/VmHWM及`/proc/meminfo`的MemAvailable读取[15]。VmHWM是本进程生命周期峰值，RSS不包含独立WebView子进程；内核统计可能异步更新。面板采用约500ms的低频查询，不将这些指标当作全应用PSS或严格瞬时峰值。

层进度由真实原生模块生命周期产生：加载开始、加载完成、恢复状态、开始计算、完成计算、保留或释放；完成次数只在计算成功返回后增加。宿主测试检查标准/混合驻留的句柄复用与省内存模式的重复加载、所有路径的释放配对。界面展示层网格、输入处理、token数及最近64条事件，高频事件留在原生状态，不写入聊天持久化；关闭面板或后台暂停轮询，迟到结果不能覆盖新面板。

完整千问四组宿主图文回归及取消重启保持官方基线输出，进程树采样峰值RSS约833MiB；三模式小型LLaVA数值与事件生命周期回归通过。6项Tauri Rust、9项前端单元、32项E2E与ARM64 QA签名release构建通过。界面截图来自mock，仅说明布局；未采集Android设备内存或手机性能。详见`docs/runtime-monitor.md`和`docs/experiments/2026-10-01-runtime-monitor.json`。

## 相关工作与本项目的关系

LLM in a Flash[7]通过激活稀疏、近期神经元复用和读取组合，降低从闪存搬运权重的开销。PowerInfer-2[8]进一步针对手机研究神经元簇缓存及CPU/NPU流水。本项目当前采用稠密模型逐层驻留，没有实现上述神经元预测与NPU路径，因此不能直接引用论文吞吐率作为本项目性能。

FlexGen[9]联合安排GPU、CPU和磁盘中的权重/激活/KV位置，主要面向批量吞吐。本项目借鉴按层处理一组输入、减少重复加载的原则，但单会话解码仍须权衡延迟。Accelerate[12]和llama.cpp[13]提供了模块卸载及文件映射方面的实现参考；当前Android计算由固定版本ExecuTorch[4]执行，Python参考框架不直接部署到手机。

AWQ[10]研究校准驱动的低比特权重，KIVI[11]研究KV缓存量化。它们分别对应后续的权重精度优化和缓存压缩；本轮“只保存KV、共享临时工作区”不降低数值精度，也不能称为实现了AWQ或KIVI。小模型对照使用官方Qwen3.5-0.8B[14]。Tauri移动插件与Windows Job Object的接口分别依据官方文档[5–6]。

## 参考文献

以下论文采用正式会议条目或明确标注的预印本；模型/代码/文档链接访问日期为2026-10-01。正文中的性能结论以本项目实验记录为依据，引用文献不代表已复现其全部系统。

[1] Liu H, Li C, Wu Q, Lee Y J. **Visual Instruction Tuning**[C]. NeurIPS, 2023. [论文](https://arxiv.org/abs/2304.08485).

[2] Liu H, Li C, Li Y, Lee Y J. **Improved Baselines with Visual Instruction Tuning**[C]. CVPR, 2024. [论文](https://arxiv.org/abs/2310.03744).

[3] LLaVA-HF. **LLaVA-1.5-7B-HF model card and weights**[EB/OL]. [模型仓库](https://huggingface.co/llava-hf/llava-1.5-7b-hf).

[4] PyTorch / ExecuTorch contributors. **ExecuTorch v1.5.1: LLaVA example and native runtime**[CP/OL]. 本项目固定提交 `3b60683923245cf472b7323426920e15623ba361`. [源码](https://github.com/pytorch/executorch/tree/v1.5.1).

[5] Tauri contributors. **Develop Mobile Plugins**[EB/OL]. [官方文档](https://v2.tauri.app/develop/plugins/develop-mobile/).

[6] Microsoft. **Job Objects**[EB/OL]. [官方文档](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects).

[7] Alizadeh K, Mirzadeh S I, Belenko D, et al. **LLM in a flash: Efficient Large Language Model Inference with Limited Memory**[C]. ACL, 2024: 12562–12584. DOI: 10.18653/v1/2024.acl-long.678. [正式论文](https://aclanthology.org/2024.acl-long.678/).

[8] Xue Z, Song Y, Mi Z, et al. **PowerInfer-2: Fast Large Language Model Inference on a Smartphone**[EB/OL]. arXiv:2406.06282v3, 2024. [论文](https://arxiv.org/abs/2406.06282v3)；[项目入口](https://github.com/Tiiny-AI/PowerInfer).

[9] Sheng Y, Zheng L, Yuan B, et al. **FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU**[C]. ICML, PMLR 202, 2023: 31094–31116. [正式论文](https://proceedings.mlr.press/v202/sheng23a.html)；[FlexLLMGen代码](https://github.com/FMInference/FlexLLMGen).

[10] Lin J, Tang J, Tang H, et al. **AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration**[C]. MLSys, 2024, 6. [正式论文](https://proceedings.mlsys.org/paper_files/paper/2024/hash/42a452cbafa9dd64e9ba4aa95cc1ef21-Abstract-Conference.html)；[代码](https://github.com/mit-han-lab/llm-awq).

[11] Liu Z, Yuan J, Jin H, et al. **KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache**[C]. ICML, PMLR 235, 2024: 32332–32344. [正式论文](https://proceedings.mlr.press/v235/liu24bz.html)；[代码](https://github.com/jy-yuan/KIVI).

[12] Hugging Face. **Accelerate: Loading big models into memory**[EB/OL]. [官方文档](https://huggingface.co/docs/accelerate/main/concept_guides/big_model_inference).

[13] ggml-org contributors. **llama.cpp: memory-mapped model loading**[CP/OL]. [mmap源码](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-mmap.cpp).

[14] Qwen Team. **Qwen3.5-0.8B model card and weights**[EB/OL]. 本项目固定revision `2fc06364715b967f1860aea9cf38778875588b17`. [官方模型](https://huggingface.co/Qwen/Qwen3.5-0.8B).

[15] The Linux Kernel contributors. **The /proc Filesystem**[EB/OL]. `VmRSS`、`VmHWM`与`MemAvailable`字段及统计限制，访问于2026-10-01。[官方文档](https://docs.kernel.org/filesystems/proc.html)。
