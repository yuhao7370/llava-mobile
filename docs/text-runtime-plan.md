# 文本组件与完整原生问答

## 范围与约束

接续 `853873b`，复用已验证的 FP32 视觉组件和本地 LLaVA recipe。用户已授权继续开发；训练已完成，但不得结束其他应用。所有新增文件与临时文件留在 E 盘，继续使用受监督工作进程。

本阶段目标是导出文本组件、token embedding，并通过 ExecuTorch 原生运行时串联图文问答。先实现可复现的 Python 调度器，计算由 `.pte` 原生模块完成；C++/Rust/Tauri 与真机集成另行验证，不能把调度器写成已经完成手机应用。

## 决策记录

- Ruling: 逐 Transformer 层导出独立 `.pte`，另导出 embedding 与最终 norm/output — 主机只有约 13GiB 可用内存，避免同时保留全模型浮点、量化和已打包权重 — 代价是更多文件和运行时调用，尚需测量性能与 Android 可用性。
- 复用 ExecuTorch 1.5.1 官方 TransformerBlock、HF RoPE、KV cache 与 SDPA 自定义算子；Linear 初始按 `8da4w`、group 128。量化未通过真实原生比较时明确失败，不用随机小模型结果冒充真实模型正确性。
- Ruling: 小模型发现 Windows wheel 缺少 `llama::update_cache.out`，改用已有 `aten::slice_scatter.out` 维护缓存，并保留官方普通 SDPA 路径 — 不修改系统库或重新编译整套工具链即可验证 — 代价是额外缓存复制，性能需实测。缓存初始状态显式序列化，避免未初始化未来位置污染注意力。
- Ruling: 预填充按最多 32 token 分块，KV 上下文仍为 768 — 限制每个已加载层的动态激活内存，避免 32 层同时按 768 token 分配大缓冲 — 代价是更多调用及分块调度。
- 先保留 FP32 token embedding 作为精确对照（约 0.5GB），避免在解码器正确性尚未确认时引入额外混杂；后续量化可单独比较。

## 任务及通过条件

1. 小型模型验证：从 HF checkpoint 精确映射层权重；FP32 分层 eager 与 HF 完整前向一致；导出后测试 prefill、多次单 token decode 和会话重启。缺失/形状错误的权重必须失败。
2. 单个真实层试验：按需读取、量化、导出及原生比较，记录逐阶段日志和内存。通过后才批量导出 32 层。
3. 导出组件集合：保存大小、SHA256、来源版本、接口、上下文长度与验证结果；中断后仅复用哈希验证过且配置一致的已完成组件。
4. 串联真实图文问答：视觉特征、前后文本嵌入、32 层解码与输出头，测试 EOS/上下文边界、输入完整性、重复会话和结果记录。保留原始回答与指标。

## 接口

- embedding: `[1,N]` int64 token IDs → `[1,N,hidden]` FP32。
- block: `[1,N,hidden]` FP32、`[1]` int64 起始位置 → 同形状 FP32；每层独立持有 KV cache。
- output: `[1,N,hidden]` FP32 → `[1,vocab]` FP32 最后 token logits。
- N 需要覆盖单 token 与预填充；上下文默认 768。调度器在调用原生模块前验证位置、总长度和 token 范围。

## 进度

- [x] 小模型及缓存回归：HF FP32 对照、原生预填充/单 token/重启、最大块长均通过；全套 61 项测试通过。
- [x] 首层真实导出与验证：`20260930T002905370238Z-export-text-fc773a`，118,378,880 字节，最大相对误差 `7.15e-5`，Job 提交峰值约 5.95GiB；预算校准为 7GiB 加 3GiB 余量。
- [x] 全部组件导出：34 个组件，文本产物共 6,226,271,488 字节，整包 build `0f3bb08bb85fa8c5`。
- [x] 原生图文生成：`20260930T023312878320Z-infer-native-2937a5` 成功输出与图片相符的栈桥、湖面和远山描述；报告证据另存于 `docs/experiments/2026-09-30-native-llava.json`。

Pre-flight: embedding/vision 输出 dtype 均为 FP32，hidden 均应为 4096；块输出直接作为下一块输入。图像占 576 token，系统模板和问题仍计入 768 的总长度。分层缓存的起始位置必须一致。

缓存初始化验证直接检查序列化的 mutable data 字节数。上游 emitter 对任何可变 buffer 都会发提示，即使已经初始化；不根据这条提示推断状态缺失。当前保留上游提示，没有屏蔽错误。

第二层初次验证在 131,072 个元素中有 5 个超过逐点阈值，整体相对 L2 为 0.000286。按官方导出流程统一 MATH SDPA 参考后差异未改变，没有据此声称修复了内核。

Ruling: 量化组件以有限值、形状、相对 L2 ≤0.001（SQNR ≥60dB）为原生一致性门槛，保留最大误差和逐点超限数作诊断；未量化组件继续同时检查逐点阈值 — 量化输出存在离散舍入边界，逐点相对误差不能单独代表整体误差；60dB 是本项目选定的标准，并非官方统一要求 — 代价是需通过剩余层及实际问答进一步检验局部误差是否影响结果。此前失败日志保留。

官方量化文档建议优先进行具体任务评估，并可用 SQNR 等通用指标作粗略比较：[ExecuTorch Quantization Overview](https://docs.pytorch.org/executorch/stable/quantization-overview.html)。本阶段的组件测试仅验证原生与量化 eager 路径，不代表对原始 FP32 模型的量化质量。

第三层在 60dB 门槛处停止（约 57.3dB）。继续追踪发现明确的协议差异：ExecuTorch 1.5.1 `backends/xnnpack/operators/node_visitor.py::get_quant_params` 对 per-channel-group scale 无条件转 BF16，而 TorchAO 初始参考保留 FP32 scale。新增回归先确认当前 scale 为 FP32，再指定 `weight_scale_dtype=torch.bfloat16`，使参考与目标格式一致；维持现有 60dB 门槛，不再扩大容差。该变化改变模型量化规格，生成新 build ID，旧失败产物保留。

修复后的真实第三层 run `20260930T010511250981Z-export-text-954793` 成功，最差相对 L2 `9.24e-5`，prefill 4 与单 token 样例约 `1e-7`，逐点超限数均为 0。小型原生模型另验证了最后一个缓存位置（15/16）及随后的会话重启。完整测试集 71 项通过（73.95 秒）；上游可变 buffer 提示与弃用提示保留。

层 0–15 已通过，层 16 在 32-token 探针上仍达到约 0.00140 的相对误差。没有扩大 60dB 标准；将这一层的 `feed_forward.w2`（down projection）恢复为原始权重的 FP32 表示，其余 Linear 仍为 8da4w/BF16 scale。真实 run `20260930T013856068109Z-export-text-71f640` 通过，最差相对 L2 0.000317，产物 275,484,288 字节。

Ruling: 采用可追溯的局部混合精度覆盖 — 严格单独验证覆盖组件，再与相同 checkpoint、核心编译器、版本、上下文和维度的已验证组件组装 — 代价是每个覆盖层约增加 150MiB 文件大小，最终内存与回答仍需整体实测。`--adaptive-precision` 只对有完整比较数据、正常 Python 失败退出且误差超限的层启用覆盖；内存中止、崩溃、超时等不会自动当作精度问题重试。

分词器、模板和预处理配置作为小文件复制到最终模型包，逐文件保存哈希，避免修改打包配置时通过硬链接改坏原始 checkpoint。原生推理使用这些配套文件，不加载原始 `.safetensors` 权重。

层 21 的 down FP32 回退仍未通过：最大相对误差从 0.004335 降到 0.001386，仍高于 0.001。进一步运行受监督诊断：七个 Linear 在相同输入下的原生/量化 eager 差异约 `2e-7–6e-7`；整层边界探针显示首个 RMSNorm 的约 `6.8e-7` 差异经过 Q/K/V 激活量化后变成约 `2.3e-4`，注意力输出投影与后续 FFN 的动态舍入继续放大偏差。将真实原生的中间输入送给 eager Linear 后，两者重新一致到约 `1e-7`，支持舍入误差传播的解释。

Ruling: 对 down FP32 后仍有完整数值失败记录的层，最多再尝试一次同时保留 `attention.wo` FP32 — 截断两处观测到的误差放大，同时保持 Q/K/V、gate/up 等权重量化 — 代价是额外增加约 55.8MiB；不对资源不足或进程异常进行精度重试。层 21 的该方案在 `20260930T020931632480Z-export-text-7d8f94` 通过，最大相对误差 0.000336，产物 333,941,888 字节。

诊断源代码保存于 `scripts/diagnose_projection.py` 和 `scripts/diagnose_block.py`，通过同一 Job Object、资源预检和单任务锁运行，不发布诊断产物。证据和失败对照见 `docs/experiments/2026-09-30-text-diagnostics.json`。这些探针是用于实现校验的随机隐状态，不是正式图文任务质量数据。

最终模型包：11 层保留 down projection FP32，其中层 21、25 另保留 attention 输出投影 FP32；共 13 个文本 Linear 为 FP32，其余 212 个文本 Linear 为 8da4w/BF16 scale。embedding 为 FP32，视觉分支为 FP32。全部组件的最大相对 L2 为 0.0009514（layer-24），均未超过 0.001。模型总文件大小（文本与视觉 `.pte`）为 7,482,520,704 字节，约 6.97GiB，不等于内存峰值。

首个完整原生 run：626 个输入 token，13 个生成 token（含 EOS）；回答为 `A pier overlooking a lake with mountains in the background.`。函数入口至首 token 106.93 秒，文本预填充 66.28 秒，后续解码 0.972 token/秒；Job 提交内存峰值 8,248MiB。与 GPU NF4 参考的措辞不同，但本张图片的主体一致。尚未完成正式图集、独立 C++/Rust 应用及 Android 真机验证。
