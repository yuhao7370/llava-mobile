# Android 模型接入实施记录

用户确认本轮暂无设备，先完成接入与构建。桌面已有Python监督的ExecuTorch路径；本轮将真实原生推理接到Android，仍使用Tauri界面与临时QA签名。

## 路线

- 固定ExecuTorch 1.5.1源码提交`3b60683923245cf472b7323426920e15623ba361`，与本机wheel的`git_version`一致。Maven当前仅列到1.4.0，因此从源码构建对应Android C++运行时，保留版本与构建证据。
- C++通过Module/Tensor接口执行FP32视觉组件及34个混合精度文本组件。Rust负责请求校验、分词、图片预处理、上下文预算、事件、取消与资源管理；少量Kotlin负责系统文件夹选择、模型导入和生命周期通知。
- APK不携带约7GB模型。提供可迁移的独立模型目录与固定清单，在应用内选择文件夹导入，逐文件核对尺寸和SHA256，完成后才发布为可用模型。
- Android缺少模型时显示未就绪及导入入口；具备真实推理能力后才显示本机。浏览器预览继续明确演示模式。
- 取消在模型加载、层/预填充块和token边界检查；前后台切换、页面重载、退出都要释放本请求资源。避免强行结束其他线程或应用。

## 验证安排

1. 完成原生依赖的固定版本构建，检查ABI、动态依赖和16KB对齐。
2. 用Python生成分词、模板、图片与小模型参考样本，验证移动侧数据处理和组件调度。
3. 测试不完整模型、错误哈希、路径越界、上下文过长、取消与生命周期。
4. 回归现有Windows与浏览器界面，构建并验证QA签名Android release。
5. 保存导入方式、模型/运行库身份、测试范围及未完成的真机验收项；不把编译或宿主测试写成手机7B模型已运行。

参考：[ExecuTorch Android](https://docs.pytorch.org/executorch/stable/using-executorch-android.html)、[v1.5.1源码](https://github.com/pytorch/executorch/tree/v1.5.1)、[Tauri移动插件](https://v2.tauri.app/develop/plugins/develop-mobile/)。
