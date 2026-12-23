# Tauri 聊天界面实施计划

> **For agentic workers:** Use superpowers:executing-plans inline. 本轮不分派实现；完成后进行一次独立只读审查。

**Goal:** 交付可运行的 Windows Tauri 聊天界面，并在桌面预览安卓手机布局。

**Architecture:** `apps/chat` 内复用 React 聊天组件，状态与存储独立于演示回复。Rust 原生宿主提供应用信息并将 WebView 数据留在 E 盘；未来用原生推理适配器替换演示回复。

**Tech Stack:** Rust/Tauri 2.12.0、React、TypeScript、Vite、Vitest、Playwright。

**Spec:** `docs/superpowers/specs/2026-09-30-tauri-chat-ui-design.md`

## Global Constraints

- 延续 E 盘工程与现有 feature 分支；依赖、构建、截图与应用数据放在 E 盘。
- 仅 UI 演示，不运行模型；演示标识持续可见，不对任意上传图片编造识别结论。
- 保留现有模型工具；构建最多 4 个并行任务，不终止其他应用。
- 支持 360 / 393 / 430 CSS 像素手机预览，触控目标至少 44px。

## Review Focus

- 中文输入法 Enter 与空白输入：不误发送。
- 停止/切换/删除后的迟到回复：不污染其他对话。
- 图片读取期间切换会话、无效/过大图片：正确归属并显示错误。
- 本地存储错误与进程重启：有提示，生成中消息恢复为中断。
- 手机键盘高度和长 Markdown：输入框、菜单、模态框可达，无横向溢出。

## Task 1：状态、历史与项目基础

**Files:** `apps/chat/package.json`、`src/chat.ts`、`src/storage.ts`、`src/chat.test.ts`、Tauri 配置与 Rust 宿主。

**Interfaces:** `ChatState` / `ChatAction`、`chatReducer(state, action)`；`loadState()` / `saveState(state)`；图片信息使用受限 data URL；Rust `get_app_info()` 返回版本和运行平台，不包含任意文件/进程权限。

- [x] 写状态与恢复测试并确认失败：空白消息、取消后迟到事件、切换会话、重命名/删除、恢复中断状态。
- [x] 实现 reducer、持久化、受限图片处理和明确标记的示例对话。
- [x] 固定前端依赖与 Tauri 版本，建立 Rust 宿主、CSP、E 盘构建/启动脚本。
- [x] 单元测试、TypeScript 检查、Windows Rust 编译；记录结果并提交。

## Task 2：聊天界面与手机预览

**Files:** `src/App.tsx`、`src/components/*`、`src/styles.css`、`src/demo.ts`、`src/images.ts`。

**Interfaces:** UI 消费 reducer 的 action；演示生成发送带请求 ID 的 start/chunk/finish 事件，停止用同一 ID 取消。

- [x] 先写可执行端到端场景：侧栏、新建/搜索、图片预览、发送/停止、刷新恢复、主题、手机布局、模拟键盘。
- [x] 实现欢迎页、桌面侧栏、手机抽屉、消息 Markdown、图片查看、输入区、设置及会话操作。
- [x] 实现同组件手机框与设备宽度/键盘预览，验证中文 IME 和键盘操作。
- [x] 运行前端全套测试、构建、端到端测试；查看桌面/手机/深色截图后修正布局。

## Task 3：原生验证与交付记录

**Files:** `scripts/Start-Chat.ps1`、`scripts/Build-Chat.ps1`、`docs/ui-development.md`、`docs/development-log.md`、`docs/report.md`。

- [x] 构建 Windows Tauri 可执行文件，在真实 WebView2 验证原生命令与 UI。
- [x] 完成一次独立只读审查，实质问题用回归用例修复。
- [x] 记录截图、测试数量、运行方法、E 盘数据路径和本轮尚未接入真实推理的边界。
- [x] 提交变更，交付可打开的桌面程序和浏览器预览。
