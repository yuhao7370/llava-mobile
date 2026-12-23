# 仅保存KV与混合驻留优化

**后续更新（2026-10-01，v0.5.0）**：Android已支持两个模型与三种CPU运行模式，Qwen完整原生模型与release QA APK已交付；无真机验证。最新使用方法和证据见[移动多后端](mobile-backends.md)。以下保留此前阶段的记录。

2026-10-01。在已有完整状态快照原型上继续降低内存，并在相近内存下改善生成速度。优化前进度已提交为 `599a3d0`，独立仓库位于 `E:\Repositories\llava-mobile.git`，保留全部历史；详见 `version-control.md`。

## 具体变化

此前每个decoder保存完整的约81.09MiB计划内存，其中实际K/V各12MiB。现在由 `src/llava_mobile/state_layout.py` 读取已校验PTE的小型程序头，只提取两个初始化的FP32 KV张量区域。布局绑定PTE哈希、程序头哈希、hidden/context尺寸；不识别的可变状态、动态形状、视图、外部状态、越界与重叠均拒绝，避免静默丢失历史。

32层只持久保存 **768MiB KV**。所有层复用一块 **81.09MiB工作区**，包括仍常驻的层；调用前恢复该层KV，调用后保存，临时结果在下一层覆写。C++模块与workspace用共享所有权管理，提前释放workspace句柄不会使活跃模块悬空。所有执行仍为串行，不支持同时使用同一workspace的并发forward。

增加两种实验模式：

- `compact`：每次仍只保留一个权重模块，保存紧凑KV、复用工作区，侧重最低内存。
- `hybrid`：在compact基础上，把加载成本较高的部分模块保留在内存。依据上一轮实测的“平均加载毫秒 / PTE字节”贪心选择。默认2048MiB是被选PTE大小的预算，**不是进程RSS硬上限**。本轮选中17个decoder和output，共18个常驻模块，峰值19个活跃模块。

没有改变量化权重、提示词、图片处理、KV精度或模型结构。这里只改变驻留、状态存储和调度方式；不是AWQ/KIVI量化，也不是PowerInfer神经元稀疏推理。

## 实测对照

相同LLaVA 7B权重、同一公共栈桥图、626个输入token及6个输出token。i9-10900F，进程限制6逻辑核、C++运行库4线程；未使用GPU，未清理系统页缓存。

| 模式 | 峰值RSS | 峰值Job提交 | 首token | 后续解码 |
| --- | ---: | ---: | ---: | ---: |
| 原始全部驻留 | 7.91GiB | 8.03GiB | 96.80秒 | 1.021 token/秒 |
| 前一版整块状态流式 | 3.40GiB | 3.48GiB | 96.58秒 | 0.070 token/秒 |
| 本轮compact | **1.69GiB** | **1.85GiB** | 95.78秒 | 0.073 token/秒 |
| 本轮hybrid，2048MiB PTE预算 | **3.39GiB** | **3.41GiB** | 94.71秒 | **0.143 token/秒** |

compact相对前版流式RSS再减少约50%，相对全驻留约79%。hybrid在与前版近似的进程内存下，单次短样本解码约2.04倍，仍约7秒/token，尚不足以作为流畅聊天默认值。加载次数从205降至115，累计加载/初始化约74.15→41.06秒；compact仍需205次加载，因此省内存并未解决主要速度瓶颈。

四种模式的首步完整logits逐位一致，6个输出token完全相同，回答片段均为 `A pier overlooking a lake`。首token包含校验、图像处理、加载与预填充，不含监督器/解释器启动。单图短样本、页面缓存未控制；RSS下降不代表整机缓存占用同比下降，不外推手机速度或能耗。

## 验证与修复记录

- 9项状态布局单元测试，覆盖仅保留KV、未知dtype/动态/视图拒绝、缺失KV、越界和重叠；含资源相关回归共33项通过。
- C ABI测试验证两个不同层交错使用同一workspace、预填充/解码/重置一致性、无效区域不产生部分写入、workspace所有者生命周期与过小工作区拒绝。
- 小模型compact/hybrid与旧resident输出一致；原有整块快照和Rust原生图文小模型回归通过。
- 初次工作区测试捕获PTE内部buffer从1开始、Runtime API从0开始的编号差异；修正布局转换后重新验证通过，初始失败日志保留。
- Windows DLL及Android ARM64 SO编译通过；未构建新APK，当前产品和10GiB预检门槛保持原样。Android运行、长输出、更多图片和实际能耗仍需单独验收。

完整数据、选择出的常驻层、布局和二进制身份见 `docs/experiments/2026-10-01-compact-state.json`。文献已写入 `docs/report.md` 正文及末尾14条参考文献，明确区分论文方法与本项目实现。

## 复现

```powershell
.\scripts\Build-AndroidRuntime.ps1 -HostRuntime
.venv\Scripts\python.exe scripts\benchmark_layer_streaming.py --prepare-layouts --fixture tiny
.venv\Scripts\python.exe scripts\benchmark_layer_streaming.py --compact-test
.venv\Scripts\python.exe scripts\benchmark_layer_streaming.py --prepare-layouts --fixture llava
.venv\Scripts\python.exe scripts\benchmark_layer_streaming.py --mode compact --fixture llava --image --tokens 6
.venv\Scripts\python.exe scripts\benchmark_layer_streaming.py --mode hybrid --fixture llava --image --tokens 6 --resident-mib 2048
```

hybrid需要同一模型布局的成功compact结果来选择常驻集合；该选择是工程启发式，不保证全局最优。大型任务继续使用单任务锁、Job Object、超时和系统内存余量保护。下一步优先减少反复权重打包/加载，评估Android文件后备打包缓存，再讨论产品模式接入；不把慢速实验直接切成默认聊天模式。
