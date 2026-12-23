# Tauri 与跨平台推理方案

Tauri 2 可以作为本项目 UI。它支持桌面和移动端，ExecuTorch 也支持 Android、iOS 及桌面部署；二者的跨平台职责需要分开设计。[Tauri 平台要求](https://v2.tauri.app/start/prerequisites/)、[ExecuTorch 桌面平台](https://docs.pytorch.org/executorch/stable/platforms-desktop.html)、[ExecuTorch iOS](https://docs.pytorch.org/executorch/stable/using-executorch-ios.html)

## 推荐结构

```mermaid
flowchart TD
    UI[Tauri：HTML / CSS / TypeScript 界面] --> R[Rust：命令与会话业务]
    R --> A[Android：Rust 调度 / C ABI]
    R --> D[Windows：受监督 Python 调度]
    R --> I[iOS 适配：Swift 或原生绑定]
    A --> E[各平台的 ExecuTorch C++ 运行时]
    D --> E
    I --> E
    P[Python：模型准备、量化、导出] --> M[按后端准备模型与 tokenizer]
    M --> E
```

2026-09-30 更新：Windows 已通过真实模型问答，v0.4.0 完成 Android 的 Rust/C++ 接入和 release 构建。Kotlin 负责 SAF 模型导入和生命周期，不调用旧版 AAR。宿主小模型验证通过，手机 7B 执行待真机验收；iOS 为后续适配。详见 `android-inference.md`。

Tauri UI 使用系统 WebView 呈现网页，界面仍需要 HTML / CSS；使用常见前端方案时还需少量 TypeScript。Rust 适合应用命令、配置、会话和业务逻辑；Python 主要在开发机处理模型；C++ 负责推理计算。若偏好 Rust 前端，也有相应集成路线，但首版采用简单网页前端能减少额外框架学习。

## 各平台需要适配的部分

| 目标 | 可复用部分 | 平台工作 |
|---|---|---|
| Windows | UI、业务接口、模型准备代码 | MSVC、WebView2、Windows 原生推理绑定 |
| Android | UI、业务接口 | SDK / NDK、图片与文件权限、Tauri 移动插件、AAR 或 C++ 库 |
| macOS | UI、业务接口 | Apple 构建环境、原生库、XNNPACK 或 Core ML 模型 |
| iOS | UI、业务接口 | Mac / Xcode、签名、移动插件、内存与生命周期处理 |
| Linux | UI、业务接口 | WebKitGTK 等依赖、Linux C++ 库 |

Tauri 官方允许移动插件编写 Kotlin / Java 或 Swift 代码。AAR 是一种接入方式；本项目实际使用固定版本的 C++ 源码构建，Kotlin 只处理 Android 文件与生命周期。[移动插件开发](https://v2.tauri.app/develop/plugins/develop-mobile/)、[ExecuTorch Android 集成](https://docs.pytorch.org/executorch/stable/using-executorch-android.html)

也可以让 Rust 通过 C ABI / `cxx` 直接调用 C++，共享更多推理适配代码。这需要自行处理各平台编译、链接、缓冲区所有权和回调；应在最小调用验证后决定是否统一到这条路线。

## 模型可移植性的边界

- 同一模型架构可用于不同平台，但运行时库必须针对操作系统和 CPU 架构编译。
- `.pte` 包含针对后端准备的执行内容，不能保证一个文件同时适用于 XNNPACK、QNN 和 Core ML。
- 即便都用 XNNPACK，也要验证运行时版本、算子和模型配置匹配。
- Tauri 的跨平台 UI 不代表已经实现所有平台的模型推理。
- iOS 编译需要 macOS 和 Xcode；在当前 Windows 主机上先完成 Windows / Android 验证。

## 实施顺序调整

1. 保留官方 Demo / runner 作为模型正确性的基线。
2. 用 Tauri 建立共用聊天界面和 Rust 命令接口。
3. 优先打通 Android 插件到 ExecuTorch 的模型加载、图文输入、流式输出、停止和释放。
4. 在小米真机完成课程基础要求、量化实验及历史记录。
5. 添加 Windows 推理适配，再根据可用设备扩展 macOS / Linux / iOS。

原五天计划可作为原始排期参考；实际顺序为桌面 UI、桌面真实推理，再进行 Android 原生接入和构建。Android 生命周期与真机性能仍须分别验证，不能由桌面预览或宿主小模型推断。官方 Demo 继续保留为手机模型对照。
