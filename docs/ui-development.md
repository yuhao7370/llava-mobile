# Tauri 桌面界面与手机布局预览

当前截图保留精简风格和真实推理状态。v0.3.3 优化增量历史保存，最新构建和界面验收见 `docs/experiments/2026-09-30-incremental-storage.json`，详见 `incremental-storage.md`。v0.3.2 的渲染与动效记录见 `rendering-motion.md`；v0.3.1 安全区/键盘记录见 `mobile-viewport-fix.md`；v0.3.0 模型验收见 `docs/experiments/2026-09-30-desktop-inference.json`，均保留为历史基线。此前本机 Claude Code 的模型请求名与回传标识区别见 `ui-refinement.md`。

## 当前交付

2026-09-30 完成第一版 UI，源代码位于 `apps/chat`。桌面程序为 `dist/chat-ui/llava-chat.exe`，可直接双击运行。它包含网页资源，不依赖 Vite 服务；本机已有 WebView2 运行时。本轮交付的是 Windows 调试构建，不是签名安装包。

交付程序使用 Windows GUI 子系统，启动时没有额外的控制台窗口；最终文件哈希和实际验证过的二进制绑定记录在实验 JSON 中。

默认采用浅色、蓝色强调、克制留白与圆角输入区，参考 ChatGPT 和 DeepSeek 手机版的聊天布局；标识、代码和文案为本项目独立实现，没有复制两者商标或宣称关联。参考来源见本轮设计文档。

v0.3.0 Windows 默认显示“本机”，接入真实 Python/ExecuTorch 模型，支持进度、文字流、取消、图片追问与有界历史；运行条件见 `desktop-inference.md`。浏览器和 Android QA 显示“演示”，不运行模型。Windows 环境缺失时显示“未就绪”。

## 已实现的交互

- 桌面会话侧栏、收起/展开、小屏幕抽屉，支持新建、搜索、切换、重命名、删除确认和 Markdown 文字导出。
- 欢迎页与示例对话；用户消息气泡、助手 Markdown、图片放大、复制、反馈、逐段显示、停止与重新生成。
- 本地图片选择、拖入、粘贴及移除，支持 JPG/PNG/WebP，限制 8MiB、2000 万像素；图片读取期间切换对话不会错贴到新对话。
- 桌面 Enter 发送、Shift+Enter 换行；组合输入事件不误发送。手机布局使用发送按钮，Enter 换行。
- 浅色/深色/跟随系统，标准/较大字号和发送偏好。
- 桌面右上角“手机预览”提供 360 / 393 / 430 CSS 像素宽度、安卓状态栏与手势条，以及模拟软键盘占位；使用同一套聊天组件和会话状态。

手机预览用于验证布局和可见区域，不是雷电模拟器，也不是小米真机或真实 Android WebView/输入法测试。ARM64 release QA APK 已另行构建并签名，详见 `android-qa.md`；系统图片选择、输入法和生命周期仍需在安卓验证。

## 启动与构建

```powershell
cd E:\Projects\llava-mobile

# 原生开发窗口
.\scripts\Start-Chat.ps1

# 浏览器预览：http://127.0.0.1:1420
.\scripts\Start-Chat.ps1 -Browser

# 构建并复制桌面程序到 dist/chat-ui
.\scripts\Build-Chat.ps1
```

构建最多使用 4 个 Cargo 并行任务，产物放 `.cache/cargo-target`，npm 与临时文件使用项目 E 盘目录。已有 Rust/Visual Studio/Node 工具仍来自此前安装位置。

直接运行交付程序时，WebView/IndexedDB 数据放在程序旁 `dist/chat-ui/llava-data`。开发脚本使用 `.cache/chat-data`；浏览器预览、开发 URL 与打包 URL 的 origin 不同，历史分开保存。删除或迁移应用时应同时考虑相应数据目录。

## 数据与推理边界

会话、附件和偏好通过 IndexedDB 保存；程序不上传图片或消息。生成开始时立即保存问题，随后每 800ms 保存一次流式进度，结束和普通修改后短暂延迟保存。重新加载时，未完成的回复标为已停止，不恢复不存在的后台任务。

v0.3.3将会话、消息、图片和轻量索引分开保存，草稿与生成检查点不再重复克隆全部图片。旧快照在首次成功保存时原子迁移；失败保留旧数据。旧版本占用数据库时暂停保存并提示关闭旧窗口后刷新。

存储读取异常会暂停自动覆盖并提示用户重置；写入失败持续提示。Markdown 导出只包含文字和图片名称，不是附件备份。导出时按会话 ID 读取最新状态，避免打开菜单后生成的新文字遗漏。

`src/demo.ts` 负责演示模式，`src/inference.ts` 负责本机模式。状态层使用 request ID 拒绝停止或切换后的迟到片段。Tauri 的 `get_app_info`、`get_runtime_status` 返回有限宿主状态，`start_generation`、`cancel_generation` 只控制受监督的固定模型模块，没有暴露任意命令。取消未完成时继续阻塞新任务，并保留重试停止的入口。

真实模型另存 `.dev/ui-requests` 与 `runs` 实验记录。删除界面历史不删除独立实验记录，确认框已说明；截图和测试使用隔离数据，不混入正常聊天历史。

## 验证记录

| 检查 | 结果 |
|---|---|
| Vitest 状态/恢复/推理上下文用例 | 9 项通过 |
| TypeScript + Vite 正式前端构建 | 通过 |
| Chrome 端到端用例 | 26 项通过，42.8 秒，含生命周期、安全区、动效，以及增量保存/迁移/回滚 |
| Windows Tauri 编译 | 通过，首轮约 1 分 24 秒，后续增量约 5 秒 |
| 真实 WebView2 窗口 | 打包 origin 为 `http://tauri.localhost`；各次版本与 EXE 哈希见对应验收 JSON |
| 原生交互 | 图片、发送、停止、刷新恢复、Markdown 落盘、主题及手机键盘预览通过 |
| 截图 | 桌面、手机、深色、设置及真实原生窗口已检查 |

浏览器端到端覆盖了中文输入法组合事件、迟到/停止、生成中刷新、手机输入区未被键盘占位覆盖、模态步骤切换及 Escape/焦点恢复、生成过程中打开菜单后导出完整文字。该输入法检查是合成事件，不代表真机系统输入法已经测试。

独立只读审查发现并修复两处 P2：确认弹窗切换失焦、导出旧会话快照。两处均有先失败后通过的回归；另通过回归修复流式回复期间保存防抖一直被重置的问题。没有遗留审查问题。MSVC 输出库文件创建提示被 Rust 显示为 linker warning；Playwright 保留颜色环境变量提示，均非测试失败。

复现测试：

```powershell
cd E:\Projects\llava-mobile\apps\chat
npm test
npm run build
npm run test:e2e
# 已构建后验证真实原生窗口，使用隔离的 E 盘测试数据目录。
node scripts/verify-native.mjs
# 运行本地预览后生成文档截图。
node scripts/capture-ui.mjs
```

首轮 UI 的结构化验证记录见 `docs/experiments/2026-09-30-ui.json`，当时没有运行大模型。v0.3.0 的模型实测单独记录；没有调整或结束其他应用进程。

## 界面截图

桌面欢迎页：

![桌面欢迎页](ui-screenshots/desktop-home.png)

桌面中的手机布局：

![手机布局预览](ui-screenshots/phone-home.png)

聊天与深色界面：

![手机聊天](ui-screenshots/mobile-chat.png)

![深色界面](ui-screenshots/desktop-dark.png)

## 下一阶段

把已完成的真实推理工具接到同一界面，明确模型加载、生成、取消、错误与释放状态；随后完成 Android 原生宿主/模型桥接与小米真机测试。桌面布局预览不替代这些步骤。
