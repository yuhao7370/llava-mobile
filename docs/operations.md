# 模型工具使用与实验记录

首次部署请先按[根目录教程](../README.md#setup)安装工具。下文保留各阶段的实验命令。请在项目根目录进入开发环境。

```powershell
. .\scripts\Enter-Dev.ps1
```

重新创建环境后还需安装本项目命令入口（不更新模型依赖）：

```powershell
uv pip install --python .venv\Scripts\python.exe --no-deps --no-build-isolation -e .
```

## 当前可用命令

```powershell
# 读取资源和既有训练状态，显示各阶段是否允许启动。
python -m llava_mobile status

# 下载固定 recipe 的小配置，校验并硬链接复用已下载的权重。
python -m llava_mobile prepare

# 只做图像与分词预处理；可用小型随机模型检查导出适配层。
python -m llava_mobile preprocess --image .cache\runtime\fixtures\view.jpg --check-export-adapter

# CPU FP16 和完整官方导出会先检查资源，当前可用内存通常不满足其门槛。
python -m llava_mobile infer --image .cache\runtime\fixtures\view.jpg --prompt "Describe the image in one short sentence."
python -m llava_mobile export --image .cache\runtime\fixtures\view.jpg

# 已验证的 GPU 量化参考推理，明确使用独立环境。
.venv-gpu\Scripts\python.exe -m llava_mobile infer --image .cache\runtime\fixtures\view.jpg --precision nf4 --max-new-tokens 40

# 已验证的 FP32 视觉组件，不加载 7B 文本解码器。
.venv\Scripts\python.exe -m llava_mobile export-vision --image .cache\runtime\fixtures\view.jpg --vision-precision fp32

# 实验性 INT8：完整模型当前未通过原生一致性校验，失败记录用于后续分析。
.venv\Scripts\python.exe -m llava_mobile export-vision --image .cache\runtime\fixtures\view.jpg --vision-precision int8-dynamic

# 分层文本导出：默认 4-bit；只对实测数值失败的层尝试有界 FP32 投影回退。
# 已验证且哈希一致的组件自动复用，每个新组件使用独立受监督进程。
.venv\Scripts\python.exe -m llava_mobile export-text --component all --adaptive-precision

# 单独复现某层或其覆盖版本。
.venv\Scripts\python.exe -m llava_mobile export-text --component layer-16
.venv\Scripts\python.exe -m llava_mobile export-text --component layer-16 --float-down-projection
.venv\Scripts\python.exe -m llava_mobile export-text --component layer-21 --float-down-projection --float-attention-output

# 完整文本包已经发布并完成本机问答，图像与文本计算均由 ExecuTorch 原生模块完成。
.venv\Scripts\python.exe -m llava_mobile infer-native --image .cache\runtime\fixtures\view.jpg --max-new-tokens 40
```

历史实验使用的 [view.jpg](https://llava-vl.github.io/static/images/view.jpg) 位于本机缓存。新克隆的项目可把上面所有图片路径替换为仓库中的 `apps\chat\public\example-pier.png`，也可通过 `--image` 使用自己的本地图片。

退出码：成功为 0；资源暂缓或已有本项目任务为 2；执行失败为 1；捕获到 Ctrl+C 中断为 130。不要把退出码 2 当作模型运行失败，更不能把它记成推理成功。

## 保护既有训练

独立开发机上没有需要保护的训练任务时，在初次配置时执行 `./scripts/Init-Dev.ps1 -Standalone`。它会在忽略目录中创建 `.dev/protected-workload.json`，内容为 `{"mode":"standalone"}`。CPU、内存和任务互斥检查仍然生效。

共享训练机器请省略 `-Standalone`，在同一文件中只设置 `dashboardUrl`，例如 `{"dashboardUrl":"http://127.0.0.1:8000/status"}`。将地址替换为本机已有的训练状态接口。接口应通过 GET 返回含 `training.status` 或 `run.status` 的 JSON，状态应反映真实任务。LLaVA 重任务在无法确认状态时暂停。早期千问实验脚本对离线仪表盘有单独处理，运行前应确认没有并发训练。

- 状态入口由本机 `.dev/protected-workload.json` 提供，只允许只读访问回环地址。
- 不修改、重启、暂停或终止既有训练；不修改其优先级、CUDA 环境或配置。
- 用户已确认训练结束。当前项目配置使用 6 个逻辑 CPU/计算线程，仍为低于正常优先级。只有 `reference-nf4` 工作进程可见 GPU 0，其他阶段禁用 GPU。
- 活跃训练或状态未知时，重任务拒绝启动。启动前及工作进程内部各检查一次。
- 当前以 3GiB 可用内存为启动与运行监测门槛；低于门槛时终止本项目任务。这是采样保护目标，不是对物理内存的独占预留。
- NF4 启动前必须有至少 6.5GiB 空闲显存，其中 5.5GiB 为 PyTorch 分配器上限、1GiB 为启动余量。这不是系统级显存隔离，其他应用仍可能改变使用量。
- Windows Job Object 仅容纳本次创建的进程树，设置 CPU 亲和性、优先级、提交内存上限及 kill-on-close。工作进程在挂入 Job 后才恢复执行；监督进程退出时由操作系统回收其成员。
- 终止范围由真实进程句柄和 Job Object 确定，不按进程名批量结束 Python，也不按训练 PID 执行终止。

当前宿主监督器只实现并验证了 Windows Job Object 路径，其他系统会拒绝启动工作进程；这与 Tauri/ExecuTorch 本身的跨平台支持是不同层次。v0.3.0 Windows UI 已通过 Rust 调用该监督器；Android QA 只运行演示 UI。

资源配置位于 `config/resource-policy.json`。当前内存门槛为估算加 3GiB 余量：CPU FP16 19GiB，CPU INT8 14GiB，GPU NF4 12.5GiB，完整官方导出 31GiB，视觉组件导出 10.5GiB。GPU NF4 估算已参考本次约 8.98GiB 的 Job 提交内存峰值校准，不能只看其约 1.81GiB 的 RSS。FP32 视觉导出最终 Job 提交峰值约 6.73GiB，采样 RSS 约 4.97GiB。

文本逐组件导出门槛为 10GiB，完整原生推理初始门槛为 12.5GiB；同样保留 3GiB 余量。组件导出每次最多 600 秒，原生生成最多 1800 秒。只有模型资源与数值验证均通过的组件才登记为可复用；其他应用进程不会被终止。

## 文本组件与原生调度

- 每个 Transformer 层有独立 KV cache，最大预填充块长 32，默认上下文 768。图像占 576 token；调用前检查图文 token 与输出预算。
- 基础 Linear 使用 `8da4w`、group 128、BF16 scale，与 XNNPACK 保存的格式一致；token embedding 保留 FP32。混合精度例外逐层写在最终清单 `identity.precision_overrides` 中。
- `--adaptive-precision` 仅处理带有效数值比较记录的正常失败（exit 1），不会把内存中止、原生崩溃或超时当成精度问题重试。每层最多两档回退：down FP32，再增加 attention 输出投影 FP32；两档仍须通过同样的整体误差门槛，否则停止并保留失败记录。
- 模型集合只有在所有组件存在且 SHA256 验证通过后才发布到 `models/manifests/llava-text-xnnpack.json`。单独查看某层成功不能视为整模型成功。
- `processor/` 携带分词器、模板和预处理小文件，`processor-manifest.json` 记录哈希。小配置用独立副本；目录拒绝未列入清单的文件/子目录。原生推理不加载原始 safetensors 权重。
- 推理先执行视觉模块并复制特征，再释放视觉模块、加载文本组件。Python 当前负责预处理、调度和选择 token；Tauri Rust 已通过固定进程接口接入此路径，独立 C++ SDK 桥接与手机仍待验证。
- 桌面 UI 默认输出预算 64 token，支持不带图片的文字问题；CLI 默认输出预算仍为 32。UI 最多提交 6 组已完成的真实历史，按实际 token 数裁剪完整旧问答；当前问题超长时拒绝，不截断当前问题。
- `cold_ttft_ms` 从原生推理函数入口计时，包含 torch/runtime 初始化、预处理、哈希检查、加载、视觉编码和文本预填充；不包含监督器预检与进程启动。不能直接与 GPU 参考推理中不含模型载入的 `ttft_ms` 混用。

原训练监控仍只读保留；若后续关闭监控页面，状态未知会继续拒绝重任务，需明确更新本地保护对象配置。

## GPU 环境复现

```powershell
$env:UV_CACHE_DIR = 'E:\Projects\llava-mobile\.cache\uv'
uv venv .venv-gpu --python .venv\Scripts\python.exe
uv pip install --python .venv-gpu\Scripts\python.exe -r requirements\windows-gpu.lock.txt --no-deps
uv pip install --python .venv-gpu\Scripts\python.exe --no-deps --no-build-isolation -e .
uv pip check --python .venv-gpu\Scripts\python.exe
```

锁文件固定 CUDA 12.6 的官方 PyTorch/torchvision wheel 地址及 SHA256，其他包固定版本。仅修改本项目 E 盘虚拟环境；CPU 导出依赖继续使用 `requirements/windows.lock.txt`。不用另外安装系统级 CUDA Toolkit 来运行这些 wheel。

## 图像与模型契约

- 使用 `llava-hf/llava-1.5-7b-hf`，配置对齐官方 ExecuTorch 1.5.1 示例 revision。
- 输入先校正 EXIF、转换 RGB，再用 bicubic 中心裁剪到 336×336；参考路径和导出路径使用相同输入。
- 每个成功的预处理、参考或导出 run 保存 `input-canonical.png`。后续 C++/手机对比应从这份输入和相同提示词开始。
- 图像 token 计入上下文预算。默认上下文 768，最多生成 32 个 token；超出预算会在加载完整权重前拒绝。
- 导出兼容子类仅增加只读属性转发，不重复注册模块，不改变权重键名。
- `--check-export-adapter` 使用约 1.8 万参数的随机小模型检查接口、权重键名和像素归一化；它不是 7B 模型的推理或量化测试。

## run 目录

每次操作保存到 `runs/<UTC时间>-<阶段>-<短ID>/`：

| 文件 | 内容 |
|---|---|
| `run.json` | 参数、资源策略、训练只读状态、代码版本、执行结果与原因 |
| `request.json` | 传给工作进程的固定输入和策略 |
| `worker.log` | 工作进程原始输出及错误 |
| `worker-result.json` | 成功结果或工作进程第二次预检的暂缓原因 |
| `events.jsonl` | UI 推理阶段、文本快照等事件，按请求转发到窗口 |
| `input-canonical.png` | 模型实际使用的规范化图片 |
| `llava.pte` / tokenizer 文件 | 仅实际导出成功时才存在 |

时间戳使用 UTC；开发日志按北京时间日期归档。`code_version.dirty` 表示运行时是否有未提交修改。`peak_worker_rss_mib` 是采样得到的本项目进程树 RSS 总和，可能重复计算共享页，不能当成 Android PSS 或独占物理内存。

`peak_job_committed_mib` 是 Windows 记录的进程树提交内存峰值；GPU 模型还分别记录 PyTorch 显存 allocated/reserved 峰值。各指标含义不同，不能互相替换。工作进程临时文件放在当前 run 的 `tmp` 子目录。

系统强制终止监督器时，Job Object 仍会结束工作进程，但来不及写完的 `run.json` 可能停留在 `running`。这种记录是不完整实验，不能视为成功。记录中的监督器 PID 和创建时间可供核查，不应仅凭 PID 去终止进程。

## 后续真实实验

完整 7B NF4 参考推理已有单张图片实测；这不等于未量化基线、手机性能或正式准确率。视觉分支的静态和逐 token 动态 INT8 候选都未通过完整模型原生比较，当前默认并登记的产物为 FP32。

已验证组件：`models/bundles/llava-vision-fp32.pte`，对应清单 `models/manifests/llava-vision-fp32.json`。输入为 `[1,3,336,336]` 已归一化 FP32 像素；输出为 `[1,576,4096]` 图像特征。它不能独立生成文字回答。FP32 原生验收同时检查 `atol=0.002, rtol=0.001` 与整体相对 L2 ≤0.001；INT8 使用更紧的绝对误差阈值 0.0001。`*.comparison.json` 即使失败也保留数值诊断。

完整文本组件及 Windows CPU 联合运行已验证。模型包指针为 `models/manifests/llava-text-xnnpack.json`；文本与视觉 `.pte` 共约 6.97GiB。首个端到端问答的 Job 提交峰值约 8.06GiB，当前 9.5GiB 估算加 3GiB 余量可覆盖本次观测。`docs/experiments/2026-09-30-native-llava.json` 保存原始问答与计时范围。该结果不能保证所有图片、问题或其他程序负载下都有相同资源使用。

手机部署、独立 C++/Rust 应用与正式图集仍待验证。正式比较需固定图片、问题、版本、上下文和线程数，并保留失败样本。
