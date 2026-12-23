# LLaVA Chat UI

React/TypeScript 界面，Tauri 2.12.0 原生宿主。桌面与手机布局预览共用组件。当前是明确标记的界面演示，回复来自 `src/demo.ts` 固定文本，没有接入模型进程。

从仓库根目录运行 `scripts/Start-Chat.ps1` 启动 Tauri 开发版，添加 `-Browser` 仅启动浏览器预览。使用 `scripts/Build-Chat.ps1` 构建 Windows 调试程序；`-Release` 可构建优化版本。入口会把 npm 缓存、Rust 构建、应用数据和临时文件放到 E 盘工程内。

在此目录执行：

```powershell
npm ci
npm test
npm run build
npm run test:e2e
```

端到端测试使用已安装的 Chrome，不下载额外浏览器。截图复现：先 `npm run dev`，再 `node scripts/capture-ui.mjs`。

本地 IndexedDB 保存会话与图片。浏览器预览、Tauri 开发模式和打包模式的 origin 不同，历史分别保存。原生宿主优先使用 `LLAVA_UI_DATA_DIR`；未设置时，桌面数据放在可执行文件旁的 `llava-data` 中。移动端数据目录使用系统应用私有目录。本轮仅验证 Windows。

示例图片 `public/example-pier.png` 复用先前模型实验保存的 336×336 规范化输入；来源：[LLaVA 官方示例图片](https://llava-vl.github.io/static/images/view.jpg)。示例会话是用于排版的固定内容，不代表用户任意图片的识别结果。

导出 Markdown 包含文字和附件文件名，不包含图片文件。存储读取异常会暂停自动覆盖并提示重置；图片上限 8MiB / 2000 万像素。
