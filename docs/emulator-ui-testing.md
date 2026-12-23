# 雷电模拟器 UI 测试安排

用户选择先在本机雷电模拟器验证 UI，手机端推理与性能仍在小米 17 Pro Max 上验证。

当前已准备好 Tauri 验证 APK，但正式聊天 UI 尚未实现。验证 APK 只有静态页面，可用于检查安装、启动及 WebView 显示，不能据此声称图文问答或聊天功能通过测试。

## 连接后先核实

1. 雷电实例名称与对应 ADB serial，避免把 APK 安装到其他设备。
2. Android API 级别与 `ro.product.cpu.abilist`。
3. Android System WebView 版本、屏幕分辨率、输入法与文件选择器是否可用。
4. 当前 APK 的架构为 ARM64；根据模拟器实际 ABI 决定复用该 APK 或编译原生 x86_64 版本。

在工作区 PowerShell 中进入环境，再按实际设备 serial 执行：

```powershell
. .\scripts\Enter-Dev.ps1
adb devices -l
adb -s SERIAL shell getprop ro.build.version.sdk
adb -s SERIAL shell getprop ro.product.cpu.abilist
adb -s SERIAL shell dumpsys webviewupdate
```

`SERIAL` 是连接后获得的设备标识，不应原样执行。验证 APK 的实际路径可从 `.dev/verification/native-builds.json` 的 `android_apk` 字段读取。

## 测试分层

| 阶段 | 内容 | 证据 |
|---|---|---|
| 环境验证页 | 安装、启动、页面显示、前后台恢复 | ADB 状态、启动日志、截图 |
| 正式 UI | 输入法遮挡、长文本滚动、图片选择、加载与错误状态、停止交互、历史列表 | 操作步骤、截图、崩溃日志 |
| 模型接入 | 输入图片和提示词，显示真实推理结果 | 模型与配置记录、实际回答 |
| 真机性能 | 首 token 延迟、生成速度、峰值内存与稳定性 | 小米真机上的原始测试数据 |

UI 尚未接入模型时，可使用明确标记的测试数据覆盖界面状态；模型接入后的真实结果需要单独测试。模拟器的数据不作为手机端性能结论。

## 当前状态

2026-09-29 用户确认本机尚未安装雷电模拟器。因此本次只记录测试方案，尚未执行模拟器 UI 测试。项目目录随后迁移至 `E:\Projects\llava-mobile`，后续模拟器与 UI 测试相关产物也应安排到 E 盘。
