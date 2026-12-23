# Android 模型接入 QA release 包

**v0.6.0 更新**：千问省内存启动门槛为 1.5 GiB，低于 512 MiB 时停止；增加实时内存与层执行监控。最新 APK 和口径说明见[运行状态面板](runtime-monitor.md)。

**v0.5.1 更新**：最新包为 `dist/android/llava-chat-0.5.1-qa-arm64-release.apk`。7B 省内存启动门槛 2 GiB，运行余量 512 MiB；详见[内存保护调整](android-memory-guard.md)。

**后续更新（2026-10-01，v0.5.0）**：Android已支持两个模型与三种CPU运行模式，Qwen完整原生模型与release QA APK已交付；无真机验证。最新使用方法和证据见[移动多后端](mobile-backends.md)。以下保留此前阶段的记录。

v0.4.0 APK 用于 ARM64 Android 的原生模型接入测试，包含 Rust/C++ 推理库，模型权重单独导入。暂无设备，手机执行仍待验证；安装和导入步骤见 [Android 模型接入](android-inference.md)。共享前端由同一份 `apps/chat` 源码构建；移动端能力标记由应用运行时提供。独立应用 ID 为 `dev.llava.localchat.qa`，应用名称为 **LLaVA QA**，与正式应用可并存。

## 本次交付（2026-09-30）

当前交付包含模型导入、原生推理和已完成的 UI 优化。以下数据来自本次实际验证文件。

| 项目 | 结果 |
| --- | --- |
| APK | `E:\Projects\llava-mobile\dist\android\llava-chat-0.4.0-qa-arm64-release.apk` |
| 版本 | `0.4.0` / versionCode `4000` |
| 大小 | 21,653,989 字节，约 20.65 MiB |
| 构建 | Rust release / Gradle arm64Release，debuggable=false |
| ABI | 仅 arm64-v8a |
| 运行库 | ExecuTorch 1.5.1 / XNNPACK；3 个原生库及其动态依赖均已核对 |
| 签名 | 沿用 QA RSA3072，v2/v3 验证通过 |
| 对齐 | ZIP 与全部原生库 ELF LOAD 段满足 16 KiB |
| 来源 | 应用库、推理库、libc++ 与本次 strip 后文件 SHA-256 一致 |
| 设备 | 用户确认暂无设备，未执行手机安装和真实问答 |

APK SHA256：`da32a3e3b5608b515369d396a0ba239332e04f50172b12fa55734133b6890428`。

验证时间：`2026-09-30T15:38:36.8685903Z`。完整记录：`dist/android/llava-chat-0.4.0-qa-arm64-release.verification.json`。同目录交付校验和与公开 QA 证书，不包含私钥或密码。

## 构建

在 `E:\Projects\llava-mobile` 使用 PowerShell 7：

```powershell
# 只检查工具并创建或复用本机临时签名，不编译前端、Rust 或 Gradle。
.\scripts\Build-AndroidQA.ps1 -PrepareOnly

# 完整构建当前源码并交付经校验的 APK。
.\scripts\Build-AndroidQA.ps1
```

需要 `.dev/local.json` 已配置的 JDK、Android SDK/NDK，以及 `aarch64-linux-android` Rust target。生成的 Android 工程已纳入源码，不需要重复运行 `tauri android init`；该命令会重建模板，可能覆盖本项目 QA 配置。

脚本从共享 `tauri.conf.json` 和 Android 配置合并读取版本，不固定旧版本。交付位置为：

```text
dist/android/llava-chat-<version>-qa-arm64-release.apk
dist/android/llava-chat-<version>-qa-arm64-release.sha256
dist/android/llava-chat-<version>-qa-arm64-release.verification.json
dist/android/llava-qa-public.cer
dist/android/llava-qa-certificate.json
```

首次构建可能需要下载依赖。新增 Cargo、Gradle、npm、Android 用户缓存、临时目录和产物均指向 E 盘。Cargo 限制为 4 个并行任务；Gradle 最多 2 个 worker、JVM 最大堆 2 GiB，Kotlin 编译在 Gradle 进程内进行。脚本不启动模型，也不修改系统开发者模式或操作其他应用。

## 当前源码与 release 的保证

1. 编译与模型导出一致的 ExecuTorch 1.5.1 Android C++ 运行时，然后运行共享前端正式构建。
2. 使用 `cargo build --locked --lib --release --target aarch64-linux-android --features tauri/custom-protocol -j 4` 编译当前 Rust 源码，并提供 Tauri 官方移动构建所需的包名、库名、代码生成目录和 NDK 环境。
3. 使用 NDK 工具 strip 当前库，复制到 `jniLibs/arm64-v8a`，核对 SHA256。只有这一步成功，才跳过 Gradle 的 `rustBuildArm64Release` 任务。此方式适用于当前无 Windows 符号链接权限的环境；不存在“只复制旧库”的跳过编译选项。
4. 生成未签名的 `Arm64Release` APK，然后执行 `zipalign -P 16` 和 `apksigner sign`。release 的 `debuggable` 与 JNI 调试均显式关闭。
5. 校验签名、QA 证书指纹、manifest、版本、显示名、ARM64、3 个当前库的 SHA256、动态依赖以及 ZIP / ELF 16 KB 对齐。全部通过后才更新 `dist/android` 中的 APK。

Gradle 保留脚本已经 strip 后的库字节，因此 APK 内原生库的 SHA256 可以直接与本次构建的库对应。manifest 的 QA 元数据明确写入 `buildType=release`、`purpose=native-inference-integration`、`mobileInference=true`。校验脚本也拒绝常见的私钥文件和模型权重文件进入 APK。

APK 可独立复核，路径中的版本以实际产物为准：

```powershell
.\scripts\Verify-AndroidQA.ps1 -ApkPath .\dist\android\llava-chat-0.4.0-qa-arm64-release.apk
```

独立复核不重编译。构建脚本额外传入本次 native library，对包内库进行逐字节 SHA256 对照。校验报告区分这两种情况。

## 临时签名

私钥为 RSA 3072 位、SHA256withRSA 自签名，初始有效期 90 天。首次准备创建，后续构建复用同一私钥，不会自动换签。

私钥 `llava-qa.p12` 与随机密码的 Windows DPAPI 密文 `password.dpapi` 仅保存在已被 Git 忽略的 `.dev/qa-signing`。密码不会打印或作为命令行实参传入；仅在签名子进程所需的环境变量中短暂存在，结束后清除。DPAPI 密文绑定当前 Windows 用户及机器，不能单独复制到另一台机器解密。

公钥证书和公开元数据会随 APK 交付；私钥和密码不进入 `dist`。当前签名公钥：

- SHA256：`d36aefc866ed4641edb5415eef6a2a3597b71f521ba62b14691da78b469b7651`
- 有效期：2026-09-30 06:59:18 UTC 至 2026-12-29 06:59:18 UTC
- 用途：临时本地应用与原生推理 QA，不是正式商店签名身份

证书到期时脚本停止并提示人工轮换；不会静默替换现有 QA 安装的升级身份。丢失私钥或更换证书后，已有安装通常需要先卸载才能安装同包名的新签名 APK。不要将此临时签名用于正式发布。

## 验证范围

静态检查可以证明 APK 的签名、包名、版本、release 属性、ABI 和库对齐，不能证明真机安装、WebView 渲染、触控、软键盘或推理已经通过。没有连接设备时，报告保留“未执行设备验证”。设备可用后，应实测启动、导航、主题、会话列表、输入区和键盘避让，并执行模型导入、文字/图片问答、取消与退后台测试；未导入模型时应保持“未就绪”，不能给出固定演示回复。

参考：[Tauri Android 签名说明](https://v2.tauri.app/distribute/sign/android/)、[Tauri Android 构建源码](https://github.com/tauri-apps/tauri/blob/tauri-v2.12.0/crates/tauri-cli/src/mobile/android/mod.rs)、[Android 16 KB 页支持](https://developer.android.com/guide/practices/page-sizes)。
