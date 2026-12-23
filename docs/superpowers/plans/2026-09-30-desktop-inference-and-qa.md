# 桌面推理与 QA APK 实施计划

**Goal:** 桌面 UI 使用真实本机模型，交付独立 QA 签名的 Android release 界面测试 APK。

**Spec:** `docs/superpowers/specs/2026-09-30-desktop-inference-design.md`

**Architecture:** Rust command/Channel → Python supervisor → ExecuTorch worker；Android 构建保持 UI 演示模式。

**执行分工：** 主代理实现 Python/Rust/前端集成；Android worker 仅负责 `gen/android`、Android QA 配置/脚本和签名文档，最终构建在共享代码稳定后执行。不得回滚他人修改。

## Task 1：Python 桥与可取消事件流

Files: `src/llava_mobile/events.py`, `desktop_bridge.py`, `jobs.py`, `native_runtime.py`, `inference.py`, `tests/unit/test_desktop_bridge.py`, `test_events.py`, `test_jobs.py`。

- [x] 先验证事件 UTF-8 分段、取消只影响当前 worker、父进程消失、无效图片和历史校验。
- [x] 实现 JSONL 进度/文本快照，保持现有 CLI 行为；原生运行支持纯文字和有界历史。
- [x] Python 全套测试通过，记录实际取消行为。

## Task 2：Rust 命令与前端适配

Files: `apps/chat/src-tauri/src/inference.rs`, `lib.rs`, `apps/chat/src/inference.ts`, `App.tsx`, `chat.ts`, components/tests。

Interfaces: `get_runtime_status()`, `start_generation(request, onEvent)`, `cancel_generation(requestId)`；事件为 phase/text/complete/error/cancelled，所有事件携带请求 ID。

- [x] 检查请求/单任务状态，固定子进程命令，不暴露任意执行权限。
- [x] 前端区分真实/演示/未就绪，处理进度、文本快照、错误和取消清理；保留旧演示历史的来源标记。
- [x] 单元、浏览器和原生 UI 回归；再从真实窗口完成图片、文字和取消验证。

## Task 3：Android release QA

Files owned by Android worker: `apps/chat/src-tauri/gen/android/**`, `tauri.android.conf.json`, `scripts/Build-AndroidQA.ps1`, `docs/android-qa.md`。

- [x] 初始化 QA 工程，准备临时签名和可重入打包脚本；密钥不提交。
- [x] 共享代码稳定后构建 ARM64 release，签名并验证 non-debuggable/ABI/对齐/证书/SHA256。
- [x] 记录产物位置、安装与升级限制，注明无真机验证。

## Task 4：集成验收与记录

- [x] 独立只读审查桌面进程生命周期和前端请求隔离，修复实质问题。
- [x] 保存真实回答、资源峰值、取消记录、APK 元数据与截图。
- [x] 更新开发日志/报告/操作文档，交付桌面程序和 QA APK。
