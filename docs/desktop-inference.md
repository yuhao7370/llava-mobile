# 桌面真实模型接入（v0.3.0）

本页保留 v0.3.0 的真实模型实验。v0.3.1 调整移动安全区与键盘布局，最新界面/产物身份见 `mobile-viewport-fix.md` 和对应实验 JSON；未把旧模型实验写成对新 EXE 重新执行推理的结果。

## 使用方法

双击 `E:\Projects\llava-mobile\dist\chat-ui\llava-chat.exe`。顶部显示“本机”时，发送文字或添加图片会调用本机 LLaVA 1.5 7B。加载期间会显示校验、视觉处理、文本加载和输入处理进度，随后逐步显示真实文本。

当前程序需要本项目 `.venv`、模型清单和约 6.97GiB 的已导出组件。它还不是携带运行环境的独立安装包；不要只把 EXE 移到另一台电脑。若从其他位置启动，可在该进程环境中设置 `LLAVA_PROJECT_ROOT=E:\Projects\llava-mobile`。缺少环境时显示“未就绪”，不会改用示例回复。

浏览器预览和 Android QA 使用“演示”模式。Windows 原生界面自动化使用显式 `LLAVA_UI_QA_MODE=1`，正常运行不应设置这个变量。

支持纯文字、单图问答及沿用最近图片的追问。附加新图会从新图重建上下文；演示历史不会进入真实模型上下文。最多保留 6 组已完成的真实问答，并根据 768 token 上下文逐组裁剪最旧历史；当前问题本身过长会提示缩短，默认最多生成 64 token。

每次发送都会重新校验、加载模型，CPU 图片问答首字约需一至两分钟，具体以实验记录为准。模型未常驻，取消或结束后释放资源。

## 接口和生命周期

`React → Tauri command/Channel → Rust → Python supervisor → ExecuTorch/XNNPACK worker`。

Rust 只启动固定项目解释器与模块，校验请求 ID、消息、附件与历史格式，并限制本窗口同时一个任务。Python 再校验图片内容与尺寸，执行已有资源预检、单任务锁、6 线程、低于正常优先级和 Windows Job Object 隔离。当前不是独立 C++ SDK 集成，也不使用云端模型 API。

进度和完整文本快照通过 run 的 `events.jsonl` 逐行转发，避免中文分词解码后修正尾字符造成重复或乱码。所有消息携带 request ID；停止、切换会话或删除后，迟到事件不会修改其他回复。

停止按钮、切换会话、关闭程序和页面重载均请求取消。Python 同时检查 Rust 父进程 PID 与创建时间，防止 PID 重用；仅终止该次 Job 拥有的进程树。Rust 在监督进程退出并释放锁后才发送终止事件。取消接口等待最多 12 秒，若暂未完成，UI 保留停止入口并禁止发送第二个任务；迟到的终止事件仍能恢复界面。

页面重载会取消旧任务，恢复的未完成消息标为已停止，后台仍清理时禁止再次发送。所有退出/取消逻辑都不按 Python 进程名称批量结束程序。

## 数据与记录

聊天界面历史保存在 EXE 旁 `llava-data` 的 IndexedDB；开发与测试使用各自的 E 盘隔离目录。真实推理另外保留：

| 路径 | 用途 |
|---|---|
| `.dev/ui-requests/<requestId>/` | Rust/Python 桥接请求、输入图片、取消标记和诊断日志 |
| `runs/<runId>/` | 输入、规范化图片、运行状态、模型来源、事件、回答、资源峰值和原始日志 |
| `docs/experiments/2026-09-30-desktop-inference.json` | 可提交的本轮验收索引，不包含用户私有输入 |

删除界面会话只删除界面历史，独立实验记录仍保留；删除对话/清除所有记录的确认框已经说明这一点。导出文字包含真实/演示来源和真实运行 ID。报告中的成功、失败、资源暂缓、取消必须分别统计。

## 复现验证

```powershell
cd E:\Projects\llava-mobile
.\scripts\Build-Chat.ps1
cd apps\chat
npm test
npm run test:e2e
node scripts/verify-native.mjs E:/Projects/llava-mobile/dist/chat-ui/llava-chat.exe
# 下条会实际加载 7B 模型，按项目策略检查资源并生成 run 记录。
node scripts/verify-model.mjs E:/Projects/llava-mobile/dist/chat-ui/llava-chat.exe
# 受监督进程中的错误、刷新、换会话和父进程退出；不会完成长篇生成。
node scripts/verify-model.mjs E:/Projects/llava-mobile/dist/chat-ui/llava-chat.exe --lifecycle-only
```

`verify-native` 检查真实 WebView2 宿主中的轻量界面交互。`verify-model` 使用独立聊天目录，验证本机模式、加载中取消、文字回答、图片回答、图片历史追问和重载恢复，并绑定被测 EXE 的 SHA256。两者的结论不能互相替代，也不能代表 Android 真机行为。

## 本次实测

2026-09-30，最终 EXE SHA256 为 `e438f5dc78c7d63b91d190fedf48b8b4fa79bec523d3cd3c1800661819440afe`。下表由真实窗口发送，使用 6 CPU 线程、上下文 768、最大输出 64；不是演示回复。Job 峰值指提交内存，不是 Android PSS。

| 场景 | 真实回答 | 首 token | 任务总耗时 | Job 峰值 |
|---|---|---|---|---|
| 纯文字 2+2 | 2+2 is equal to 4. | 40.204 秒 | 53.750 秒 | 8245 MiB |
| 湖面栈桥图描述 | A pier overlooking a lake with mountains in the background. | 107.611 秒 | 123.359 秒 | 8248 MiB |
| 不重新上传图片，追问材质 | Wood | 111.224 秒 | 115.063 秒 | 8252 MiB |

图片追问实际使用 1 组真实历史，输入 659 token。图片描述输入 626 token、输出 13 token（含 EOS），首 token 后解码约 0.923 token/秒。首 token 从原生函数入口计时，含校验、加载、视觉和预填充，不含监督器预检与进程启动。文字测试虽答对算术，并未严格遵循“只回答数字”的提示，不能作为指令遵循质量评估。

原生窗口观察到 21 次非空流式文本变更，最终答案与对应成功 run 一致，刷新后真实来源和回答均恢复。加载中停止在约 153ms 完成；刷新、换会话和直接结束本测试父进程分别在约 192/149/217ms 后确认监督器与 worker 均已退出。这是单次观察，不能当作时延保证。超过上下文预算的请求明确失败，UI 展示缩短问题提示。

最终 Python 全套 90 项、桥接收尾子集 17 项、Rust 3 项、前端单元 9 项、浏览器 11 项和原生 UI/模型/生命周期检查通过。初次模型验收脚本因观察请求的方式不兼容而超时，退出窗口后产生 failed/OSError run；该记录保留，没有计入成功推理或性能样本。改为观察 run 与实际 DOM 后通过。

![真实图片问答与追问](ui-screenshots/native-model-followup.png)

后续优先接 Android 原生推理与模型导入，再做前后台生命周期、软键盘、图片选择和实机性能测试。常驻模型、加载缓存和吞吐优化需要单独测量内存与延迟后再决定。
