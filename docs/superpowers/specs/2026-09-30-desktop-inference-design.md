# 桌面真实推理与 Android QA 包

## 已确认范围

用户要求先在桌面接入模型，同时在无真机情况下产出 release、临时 QA 签名 APK。用户已明确 APK 只测试界面与交互，手机推理后续接入。沿用 E 盘工程、现有模型包和简洁界面，不修改其他应用。

## 桌面链路

Tauri Rust 提供 `get_runtime_status`、`start_generation(request, onEvent)`、`cancel_generation(requestId)`。前端采用 Tauri Channel 接收 phase/text/complete/error/cancelled 事件。请求只含问题、单张图片 data URL、有限的历史问答和请求 ID，不接受 shell 命令或任意文件路径。

Rust 从环境变量或可执行文件的上级目录发现本项目，启动固定 Python 模块 `llava_mobile.desktop_bridge`。首版复用已验证的 ExecuTorch/XNNPACK CPU 路径，每次请求使用独立、受监督的 worker。这样能够在取消或应用退出后释放模型；代价是每次需要重新加载，暂不做常驻模型优化。

Python 监督器继续使用资源预检、6 线程、3GiB 余量、单任务锁和 Windows Job Object。新增取消信号与父进程存活检查，取消只终止本请求拥有的进程树。应用关闭或页面重载也触发取消。UI 在取消完成前不能开启第二个模型任务。

模型 worker 把进度和文本快照写入当前 run 的事件日志，由监督器转发给 Rust。文本使用完整快照，避免逐 token 解码过程中 UTF-8/中文碎片的回改损坏。所有事件带 request ID，前端忽略已过期事件；错误、取消与成功分别呈现并记录。

支持纯文字和单张图片问答。未重新附图的追问复用当前会话最近的图片；附上新图时，从该图之后构造上下文。只使用真实模型已完成的历史回复，不把旧演示回复当作真实推理上下文。默认最多生成 64 token，上下文 768；先从最旧的完整历史问答开始裁剪，当前问题仍超预算时明确失败，不默默截断问题。

浏览器和 Android QA 保留明确的演示模式。Windows 找不到模型环境时显示未就绪，不静默用固定演示回复冒充真实模型。原生 UI 自动化可用独立的 QA 环境变量显式切换演示，真实模型验证使用默认模式。

## Android QA

独立应用标识 `dev.llava.localchat.qa`，显示名称 LLaVA QA，ARM64，Rust 与 Gradle 都使用 release。APK 不携带约 7GiB 的模型文件，不声称具备手机推理。

生成临时 RSA3072、90 天 QA 签名，重复构建复用密钥。私钥与加密凭据只放 `.dev/qa-signing`，不进入 Git 或 APK；命令行不包含明文密码。对最终 APK 执行 zipalign 与 apksigner 校验，并核对 manifest 非 debuggable、包名/版本、ABI、证书指纹及 SHA256。无设备时只记录构建/静态验收结果。

## 验收重点

- Windows 真实图片回答和文字回答进入 UI；进度可见，不能出现假回复。
- 取消、应用退出、页面重载、切换会话、快速重复点击和迟到事件不遗留模型进程，也不污染其他会话。
- 非法/过大图片、上下文过长、环境缺失和资源不足给出简短错误；保存 run 记录。
- 现有图片/历史/主题/导出行为回归通过。
- QA APK 为真实 release 签名产物，提供可复现脚本和安装说明，不把静态检查写成真机测试。

## 参考

- [Tauri Channel](https://tauri.app/develop/calling-frontend/)
- [Tauri Android 签名](https://v2.tauri.app/distribute/sign/android/)

用户已明确授权上述开发与临时 QA 签名；本设计是工作记录，不新增审批步骤。
