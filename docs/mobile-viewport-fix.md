# 移动安全区与键盘布局修复（v0.3.1）

## 问题与原因

用户反馈全面屏上的 UI 被系统区域遮挡，键盘出现后内容被顶出可见空间。排查发现 Android `MainActivity` 启用了 edge-to-edge，却没有处理 `systemBars`、`displayCutout` 和 `ime`；网页只有输入区底部引用 safe-area，根节点固定 `100dvh`，没有监听独立变化的 visual viewport。

在桌面浏览器中用真实 CSS safe-area 仿真和替代 VisualViewport 平台事件，修复前复现：44px 顶部安全区下标题仍从 y=0 开始；可见区底部为458px时输入框底部仍在842px；560px桌面窗口的手机预览中，长草稿加附件的输入区底部到432px，而键盘从281px开始。回归判断的是实际元素边界，不是源码字符串。

## 修复

- Android 原生容器读取系统栏、挖孔和 IME 的联合 inset，按每边最大值设置 padding，避免把键盘与导航栏高度相加；显式启用 `adjustResize`。处理过的 inset 置零后继续传给 WebView，避免重复留白和键盘收起后残留空白。该策略参考 [Android WebView inset 官方文档](https://developer.android.com/develop/ui/views/layout/webapps/understand-window-insets)。
- 网页根容器跟随 `visualViewport.height/offsetTop`，监听 resize/scroll 并在 RAF 中更新。缩放时跟随真实窗口 `innerHeight`，不把缩放当成键盘；旋转仍更新高度。监听器不改变输入焦点。
- 四边 CSS safe-area 统一作用于内容、侧栏抽屉、弹窗、提示条和拖放层。Android 原生已经消化的 inset 为零，不再次扣除。浏览器使用相同 CSS；`interactive-widget=resizes-content` 作为支持它的浏览器的补充，不能代替原生处理，见 [Chrome viewport 行为说明](https://developer.chrome.com/blog/viewport-resize-behavior)。
- 消息区独立滚动；原本位于末尾时，在可见高度变化后继续贴住最新消息。用户已经向上阅读时不强制拉回底部。
- 可用高度较小时，输入区切换为紧凑排列，长草稿在输入框内滚动，附件保留为可移除缩略图，触控按钮仍为44px。手机预览改用覆盖式状态栏/手势条，真正经过安全区逻辑，键盘占位仍只用于桌面布局测试。

## 验证边界

新增4个浏览器回归覆盖：四边安全区与旋转、只有visual viewport缩小时的键盘布局和恢复、缩放期间旋转、短窗口下长草稿加附件。提示条遗漏底部安全区和缩放冻结高度也均先复现失败，再修复。

没有连接 Android 真机或模拟器，因此原生 inset 监听通过源码检查和 Android release 编译确认；浏览器仿真不能证明具体厂商 WebView、真实输入法动画或悬浮键盘行为已经验证。桌面本轮仅进行界面回归，没有运行7B模型。

复现：

```powershell
cd E:\Projects\llava-mobile\apps\chat
npm test
npm run test:e2e
node scripts/capture-mobile-viewport.mjs
cd ..\..
.\scripts\Build-AndroidQA.ps1
.\scripts\Build-Chat.ps1
```

产物、校验和与验证结果记录在 `docs/experiments/2026-09-30-mobile-viewport.json`。APK沿用原临时QA密钥，应用ID不变，版本递增到0.3.1/3001。首轮推理实测仍见0.3.0的历史记录，不将其当作对新二进制重新运行模型的证据。

最终9项单元、15项浏览器端到端测试通过；TypeScript/Vite、Android release和Windows构建通过。原生WebView2中的上传、发送/停止、历史恢复、导出、主题和手机键盘预览通过。截图测得短屏预览中输入区为y=221、高54px，键盘从y=281开始；横屏标题从左侧安全区52px开始。

APK为 `dist/android/llava-chat-0.3.1-qa-arm64-release.apk`，SHA256 `53f95845427a69cb8201bf63a7bc5cacea329e415d616eca6fa53b754bc7cbf7`。release、非debuggable、v2/v3签名、ARM64和16KB ZIP/ELF对齐校验通过；最终manifest确认为`adjustResize`（0x10）。证书与0.3.0一致，可用于同包名覆盖升级。

构建检查另复现了同一PowerShell中先构建Android、再构建Windows时，`TAURI_CONFIG`使桌面误用QA应用ID。桌面构建脚本现在清除检测到的Android构建环境，并把Cargo缓存固定在E盘；使用刻意残留的QA配置重新构建后，原生命令确认桌面ID仍为`dev.llava.localchat`。该次桌面EXE哈希为`71b21a22b3d7d8c6a3f40cbf42f9bdfab45287a2392f3159cb4c228bec51e86d`。

![带安全区的手机布局](ui-screenshots/mobile-safe-area.png)

![横屏安全区](ui-screenshots/mobile-landscape-safe-area.png)

![短窗口、附件、长草稿与键盘](ui-screenshots/mobile-short-keyboard.png)
