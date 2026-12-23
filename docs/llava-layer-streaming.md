# LLaVA 按层加载：文献、原型与内存实测

后续更新：已实现仅KV快照、共享工作区及混合驻留，见 [后续优化](llava-compact-state.md)。本文保留第一轮原型和对照数据。

2026-10-01。用户要求研究“每次只把推理需要的权重放进内存”。结论是可行，且已在当前真实 LLaVA 7B `.pte` 上验证内存下降；朴素版本的解码延迟很高，需要继续优化。本文区分论文方法、当前实测和未实现的改进，不将桌面结果写成手机结果。

## 当前实现为什么仍然占内存

模型文件已经按层拆分，原生运行时也使用 `Module::LoadMode::Mmap`，但 Rust/Python 调度仍同时持有 embedding、32 层 decoder 和 output。XNNPACK 的打包权重、每层计划内存和 KV 缓存因此共同驻留。文件分片、虚拟地址映射均不等于限制实际内存使用；每层参与稠密计算时，相关权重仍会被访问。

当前文本 `.pte` 合计 6,226,271,488 字节；视觉为 1,256,249,216 字节。embedding 约 501MiB，普通 decoder 约 112.9MiB，带 FP32 例外的层约 262.7–318.5MiB，output 约 64.6MiB。视觉计算后已有主动释放。本轮不修改量化结果、权重、分词、图片处理或模型身份。

## 论文和开源方案

| 方案 | 可借鉴内容 | 本项目适用边界 |
| --- | --- | --- |
| [LLM in a Flash，Apple / ACL 2024](https://arxiv.org/html/2312.11514v3) | 权重保留在闪存；利用激活稀疏、近期神经元复用、行列组合减少读取 | 是公开论文的方法参考；其稀疏化/预测前提不能直接套到当前原始 Vicuna/SwiGLU 权重，未验证可直接部署的官方实现 |
| [PowerInfer-2](https://arxiv.org/html/2406.06282v3)，[项目入口](https://github.com/Tiiny-AI/PowerInfer) | 神经元簇、CPU/NPU分工、缓存与I/O计算流水；预填充阶段也采用整层顺序加载 | v3包含SiLU实验，但大幅加速结果依赖特定模型、预测和平台。公开主仓库不等于本项目已有Android V2适配；论文速度不能套用到LLaVA |
| [FlexGen / FlexLLMGen](https://github.com/FMInference/FlexLLMGen)，[论文](https://arxiv.org/abs/2303.06865) | 权重、激活、KV在GPU/CPU/磁盘之间调度，块调度复用权重 | 主要优化大批量吞吐，对单用户手机聊天的低延迟参考有限；本实验的层优先预填充采用类似的复用原则 |
| [Accelerate 大模型加载](https://huggingface.co/docs/accelerate/main/concept_guides/big_model_inference) | 按模块调用前加载、调用后卸载，CPU/磁盘 offload | 适合 Python 参考实验，不是可直接放进 Android 的依赖 |
| [llama.cpp mmap 实现](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-mmap.cpp) | 文件映射、页回收和预取 | 能避免全部预读/复制，但稠密解码仍会访问各层，物理内存和页面缓存由系统调度，不能仅靠 mmap 声称达到固定RAM上限 |
| [AWQ / TinyChat](https://github.com/mit-han-lab/llm-awq) | 低比特权重、校准和高效内核，含LLaVA/VLM示例 | 值得参考以替换部分FP32例外；其CUDA/Jetson路径不是当前手机ExecuTorch的直接替代品 |
| [KIVI](https://arxiv.org/abs/2402.02750)，[代码](https://github.com/jy-yuan/KIVI) | 对KV使用非对称低比特压缩，保留必要高精度部分 | 降低缓存，不减少模型权重；迁移到本项目要重新导出并验证历史对话质量 |

对于当前稠密 LLaVA，单个输出 token 仍须经过全部 32 层。可以让它们在不同时间驻留，不能无损地任意省略尚未计算的层。Apple/PowerInfer 的“只读部分神经元”是更细粒度的稀疏计算路线，涉及预测、阈值或模型改造与质量验证。

## 已实现的原型

`native/llava_engine/engine.cpp` 增加可选择的外部 planned-memory 分配及状态拷贝接口。常规加载接口保持原有行为；实验加载接口允许在销毁模块前保存张量内存，重载同一 `.pte` 后恢复，保留 KV 信息。

```mermaid
flowchart LR
    F[磁盘上的层权重] --> L[加载当前层]
    K[RAM中的缓存状态] --> L
    L --> C[执行当前层]
    C --> S[保存缓存状态]
    S --> K
    S --> U[释放当前层权重与运行时]
    U --> N[下一层 / 下一个token]
    N --> L
```

预填充采用层优先调度：一层加载后处理全部输入的32-token小块，再卸载，避免为每个输入块反复加载同一层。解码每个token逐层加载/恢复/执行/保存/释放。视觉组件仍只在开头执行一次并释放。

这版保存的是**整块计划内存**，包括KV与临时工作区，并非最优的仅KV方案。状态仅限同一进程、相同运行时和相同已校验PTE；不作为跨版本checkpoint持久化。此模式只由实验脚本使用，未启用到Tauri/Android UI。

## 真实7B对照结果

同一量化模型、公共栈桥图片、626输入token、最多6输出token。Windows / i9-10900F；工作进程限6逻辑核、低优先级，C++ XNNPACK为4线程；不使用GPU，不清空系统文件缓存。

| 指标 | 全部文本模块驻留 | 单模块流式 |
| --- | ---: | ---: |
| 工作进程采样峰值RSS | 7.91GiB | **3.40GiB** |
| Windows Job峰值提交内存 | 8.03GiB | **3.48GiB** |
| 首token | 96.80秒 | 96.58秒 |
| 后续解码 | **1.02 token/秒** | 0.070 token/秒，约14.2秒/token |
| 同时存活模块上限 | 34 | **1** |
| 模块加载次数 | 35（含视觉） | 205 |
| 模块加载/初始化累计时间 | 13.53秒 | 74.15秒 |
| 状态拷贝累计时间 | 0 | 2.72秒 |
| 回答片段 | `A pier overlooking a lake` | 同左 |

RSS下降 **56.97%**，提交内存下降 **56.61%**。首步完整logits逐位一致（最大绝对误差0），6个输出token ID全部相同。首token包括哈希、准备、视觉、加载和预填充，不含监督器/解释器启动；不和其他计时范围混算。

流式运行累计调度约38.61GB的PTE文件大小，**不代表实际闪存读取量**：embedding只读取所需行、系统页面缓存可能命中，文件访问和XNNPACK初始化/重打包成本交织。下降指进程RSS/提交量；可回收的文件页仍可能留在系统缓存中，不能据此宣称整机RAM总占用同步下降57%。内存紧张导致这些页面被回收后，真实闪存读取可能令速度更低。本机没有清页缓存以免影响其他应用；手机UFS冷读、能耗与温升仍待实测。这只是单图短输出的功能/资源对照，不是正式准确率或稳定性结论。

证据：`docs/experiments/2026-10-01-layer-streaming.json`。原始run分别为 `20261001T043314453842Z-infer-native-e89114`、`20261001T043504797244Z-infer-native-52bf32`。还完成了小模型状态重载/重置与错误尺寸拒绝、图文A/B、既有Rust/C++小模型回归，以及Windows/Android运行库编译。未构建新APK、未执行Android设备测试。

## 下一步按收益排序

1. **仅保留KV，复用临时工作区。** 实测当前32层计划内存总计2.53GiB；按32层、K/V、768位置、4096宽、FP32计算，真正KV约0.75GiB。理论上有约1.78GiB不必为每层永久保留，需通过明确状态布局/新导出接口实现。它不能直接等同于整机峰值再降1.78GiB，视觉阶段也可能成为峰值。
2. **避免每个token重复初始化和打包权重。** 当前版本源码的 `backends/xnnpack/runtime/XNNWeightsCache.h/.cpp` 已有文件后备打包缓存与索引接口，非Windows分支使用mmap；Android是候选验证目标。需要确认现有PTE的named-data、缓存版本/硬件身份和同步回收，不能把“代码存在”写成已启用。也可保留部分高加载成本层，在内存预算内折中。
3. **把FP32精度例外改成经校准的INT8或更合适的低比特。** 11个down投影和2个attention输出投影若由FP32改INT8，单纯权重的理论减量约1.48GiB，未计量化元数据。之前INT4存在数值问题，不能直接删掉精度例外；必须复测层误差和完整图文输出。
4. **进一步拆分视觉编码器。** 当前视觉仍是完整的约1.17GiB FP32权重组件，文本省下来后它可能成为峰值来源；视觉按block执行没有自回归KV的复杂度，值得单独导出验证。
5. **最后再考虑神经元预测/稀疏化及更激进KV量化。** 研究潜力大，工程与质量验证成本也高，作为后续实验，不作为本轮可交付保证。

实用选择是提供内存预算下的混合驻留策略，而不是将当前约14秒/token的极限省内存原型直接设为默认聊天模式。APK的原10GiB预检值暂不下调：桌面结果不能作为手机安全门槛。

## 复现

```powershell
.\scripts\Build-AndroidRuntime.ps1 -HostRuntime
.venv\Scripts\python.exe scripts\benchmark_layer_streaming.py --snapshot-test
.venv\Scripts\python.exe scripts\benchmark_layer_streaming.py --fixture tiny --mode resident --image --tokens 6
.venv\Scripts\python.exe scripts\benchmark_layer_streaming.py --fixture tiny --mode stream --image --tokens 6
.venv\Scripts\python.exe scripts\benchmark_layer_streaming.py --fixture llava --mode resident --image --tokens 6
.venv\Scripts\python.exe scripts\benchmark_layer_streaming.py --fixture llava --mode stream --image --tokens 6
```

小模型fixture来自此前的 `scripts/prepare_mobile_native_test.py`；真实模型复用原清单。脚本使用同一项目单任务锁、Windows Job限制、3GiB系统余量及超时。旧仪表盘离线的例外仅适用于用户已明确结束的训练；二次预检若发现活跃训练仍拒绝执行。
