# 版本管理与本机独立备份

> 下文记录早期本机开发环境。公开源码见 [yuhao7370/llava-mobile](https://github.com/yuhao7370/llava-mobile)，首次部署请使用 [README](../README.md)。公开版从独立快照开始，未包含课程原件和本机历史。

2026-10-01 用户要求新建 Git 仓库、提交当前进度，然后继续优化。

检查发现工作目录 `E:\Projects\llava-mobile` 已有完整 Git 历史，当前分支为 `codex/model-pipeline`，工作区干净，尚无远程。保留这段历史，以 `599a3d0` 创建优化前检查点（父提交 `f40dd7b`，代码内容相同）。

另建独立本地 bare 仓库：`E:\Repositories\llava-mobile.git`，工作仓库 remote 名称为 `local-backup`。通过 `git clone --bare --no-hardlinks` 复制历史，不与工作仓库共享对象文件硬链接。`git fsck --full` 检查通过；存在少量源仓库继承的未引用 blob，不是对象损坏。

用户尚未指定 GitHub 等托管平台，因此当前没有公开发布或创建云端仓库。本机备份和工作目录在同一块盘，不等于异地备份。后续提交可显式同步：

```powershell
git push local-backup HEAD
```

恢复到另一个空目录时可执行：

```powershell
git clone E:/Repositories/llava-mobile.git E:/Projects/llava-mobile-restored
```

模型、Python环境、构建缓存、APK/EXE、QA私钥及密码均按现有 `.gitignore` 排除。仓库保存代码、依赖锁定文件、模型清单、报告与实验摘要；大型本机产物应按对应构建/下载文档恢复。
