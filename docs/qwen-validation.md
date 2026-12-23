# Qwen3.5-0.8B 下载与验证（2026-10-01）

**后续更新（2026-10-01，v0.5.0）**：Android已支持两个模型与三种CPU运行模式，Qwen完整原生模型与release QA APK已交付；无真机验证。最新使用方法和证据见[移动多后端](mobile-backends.md)。以下保留此前阶段的记录。

结论：官方权重已下载并校验，中文文字、图像描述和追问的本机参考推理可用。两种代表性文本层及固定尺寸视觉组件已通过 ExecuTorch 和独立 C++ C ABI 数值验证。完整 24 层的 ExecuTorch 图文生成、量化和 Android 接入仍未完成；现有 v0.4.0 APK 继续运行 LLaVA。

## 模型与环境

- 来源：`Qwen/Qwen3.5-0.8B`，revision `2fc06364715b967f1860aea9cf38778875588b17`。[官方模型卡](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- 可直接交给 Transformers 的目录：`E:\Projects\llava-mobile\models\bundles\qwen3.5-0.8b-2fc06364715b967f`。
- 12 个交付文件共 **1,769,978,895 字节（约 1.77GB / 1.65GiB）**，权重文件为 1,746,942,600 字节。保留许可证、分词器、模板和图像/视频预处理配置。
- 下载校验包括 LFS SHA-256、普通文件 Git blob hash、文件大小、488 个 tensor 的索引和形状。原始清单：`models/manifests/qwen3.5-0.8b-source.json`。
- 文件中存储参数共 **873,438,784**：文本 752,393,024，视觉 100,592,896，MTP 20,452,864。绝大部分为 BF16；本次常规生成不使用 MTP。这是 checkpoint 存储计数，不把型号名 0.8B 当作全文件精确计数。
- 模型目录与 Hugging Face 缓存以 NTFS 硬链接共享原始文件，避免重复占用磁盘；不要原地修改权重。
- 独立 `.venv-qwen`：PyTorch 2.14.0+cpu、torchvision 0.29.0+cpu、Transformers 5.18.0、tokenizers 0.23.2。`uv pip check` 通过，锁定文件为 `requirements/windows-qwen-reference.lock.txt`。已工作的 `.venv` / `.venv-gpu` 不升级。

## 本机参考推理结果

硬件为 i9-10900F，限制 CPU 6 线程/逻辑核 14–19，低于正常优先级。未使用 RTX 3070。模型加载为 FP32，greedy、关闭 thinking、每次最多 96 输出 token；图像像素预算最多 384²，本轮各图实际为 320×320 / 100 个视觉 token。

| 用例 | 输出摘要 | 首 token | 后续解码 |
| --- | --- | ---: | ---: |
| 中文加法 | `5` | 0.323 秒 | 样本过短，不据此评估稳定速度 |
| 中文解释离线运行 | 能生成完整中文句子，但“完全从网络中移除”的措辞过于绝对 | 0.335 秒 | 6.66 token/秒 |
| 公共栈桥图描述 | 识别木制栈桥、湖面、远山与森林 | 1.211 秒 | 6.72 token/秒 |
| 带历史的材质追问 | `木头` | 1.463 秒 | 样本过短 |
| 同一问题 + 纯红图 | `红色` | 1.134 秒 | 样本过短 |
| 同一问题 + 纯蓝图 | `蓝色` | 1.158 秒 | 样本过短 |

模型加载约 **2.74 秒**；进程组峰值提交内存 **4.50GiB**。表中首 token 是模型已加载后的生成耗时，不含加载/预处理；不能拿它和先前 LLaVA 的冷启动首 token 直接计算加速比。红蓝对照能排除这两例中固定回复的情况，但六项关键词检查不能代表正式视觉/中文准确率。

参考 run：`runs/20261001T032736902492Z-reference-af25f1`。首次推理六例也完成，但结果元数据中的 Python set 无法序列化；修正记录脚本后重新运行，失败 run 保留，不将它计作成功实验。

## ExecuTorch 兼容性发现与处理

使用已有固定 ExecuTorch 1.5.1，先按其 Qwen3.5 FP32 静态形状路径尝试整模型文本导出。

1. Wheel 没有打包示例 JSON 配置，改为读取同一版本源码中的 `0_8b_config.json`。
2. 整模型追踪发生 Windows access violation，退出码 `3221225477`。记录到峰值提交约 12.8GiB，接近该任务的内存预算；尚不能把崩溃唯一归因于内存。未取消保护或改写既有推理环境，转为小组件验证。
3. 原始视觉 forward 的动态 `lengths.tolist()` / `torch.split` 无法直接 `torch.export`。为单张 320×320 图片固定 grid，预计算位置、将单 patch 的 Conv3d 等价表示成 Linear，去掉动态分段。先与完整 Transformers 视觉输出比较，再导出；没有修改学习到的权重。
4. XNNPACK 的 GELU 转换未保留 `approximate='tanh'`，初次视觉原生输出最大差异 0.0292，数值检查失败。仅在本项目导出分区中排除 GELU，让 portable kernel 保留该参数，其他可支持算子继续交给 XNNPACK。修正后通过比较。
5. 初次 DeltaNet 层 `.pte` 含 `llama::gated_delta_rule.out`，现有 Python/应用通用运行库未注册此算子。验证进程中启用上游数学实现并导出基础算子，不修改安装包源码。完整注意力层复用已验证的 slice-scatter KV 更新。

最终组件结果：

| 组件 | `.pte` 字节 | 对照范围 | C++ 最大绝对误差 |
| --- | ---: | --- | ---: |
| 第 0 层 DeltaNet | 87,662,720 | 37 个真实 HF 中间输入，含状态重置 | 1.85×10⁻⁶ |
| 第 3 层完整注意力 | 75,011,200 | 同样 37 个输入，含 KV 与重置 | 8.34×10⁻⁷ |
| 视觉编码器/投影 | 396,931,840 | 一张 320×320 图，输出 `[100,1024]` | 3.61×10⁻⁵ |

视觉相对 L2 误差 1.21×10⁻⁵。各组件先由 ExecuTorch Python runtime 执行，再由现有 `llava_engine.dll` 的独立 C ABI 执行；后者是 Windows x86-64、4 个运行库线程。它们证明当前通用 C++ 接口能执行这些组件，**没有证明完整 Qwen 图文问答或 ARM64 手机结果**。未导出其余 22 层、embedding/output 的手机版本，也未做 Qwen 量化。

原始成功组件在 `runs/20261001T034244574316Z-export-34dd51` 和 `runs/20261001T034320919615Z-export-170788`。完整实验记录（包括失败、哈希、环境和资源）：`docs/experiments/2026-10-01-qwen-validation.json`。

## 复现

在 E 盘项目根目录、PowerShell 7 中执行。依赖缓存和临时目录继续放在 E 盘：

```powershell
. .\scripts\Enter-Dev.ps1
$env:UV_CACHE_DIR = "$PWD\.cache\uv"
$env:TEMP = "$PWD\.dev\qwen"
$env:TMP = $env:TEMP
uv venv --python .venv/Scripts/python.exe .venv-qwen
uv pip install --python .venv-qwen/Scripts/python.exe -r requirements/windows-qwen-reference.lock.txt --index https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe scripts\download_qwen.py
.venv\Scripts\python.exe scripts\validate_qwen.py --stage reference
.venv\Scripts\python.exe scripts\validate_qwen.py --stage layer-reference
.venv\Scripts\python.exe scripts\validate_qwen.py --stage export-layers
.venv\Scripts\python.exe scripts\validate_qwen.py --stage export-vision
.venv\Scripts\python.exe scripts\validate_qwen.py --stage lower-vision
```

上述环境创建仅用于未创建 `.venv-qwen` 的情况。原生对照还需要前一阶段已构建的 `.cache/native/host/llava_engine.dll`；缺失时运行 `scripts/Build-AndroidRuntime.ps1 -HostRuntime`。所有重计算按顺序运行并共享项目单任务锁。

`--stage export-text` 保留整模型导出失败的复现入口，可能再次崩溃，不是推荐接入路线。`--stage native-text` 仅用于将来整模型导出成功后做独立对照。

资源监督复用 Windows Job Object、超时、CPU 限额和至少 3GiB 余量。用户此前已说明训练结束；旧仪表盘离线仍记录为 unknown，仅在本验证任务的策略副本中关闭该旧状态门槛。下载/文件校验不启动大模型。基础工具回归 29 项通过。

## 下一步

建议采用已验证的分组件路线完成其余层与 embedding/output，加入图像位置编码、分词及模板的跨语言对照，再做完整原生图文生成与量化比较。完整结果通过后才能增加应用模型切换和新的 QA APK；当前原始 BF16 文件不能导入只接受固定 LLaVA 清单的 v0.4.0 APK。

补充资源回归：旧仪表盘离线的例外不会绕过新观察到的活跃训练；二次门槛继续拒绝活跃训练，也不绕过内存和CPU限制。新增2项测试通过。
