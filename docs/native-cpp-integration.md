# C++ 集成检查与接口准备

v0.4.0 已实现独立 C++ / Rust C ABI，并编译 Android ARM64 运行库及 Windows 小模型验证 DLL；详细实现和验证边界见 [Android 接入](android-inference.md)。桌面交付应用继续使用已验证的 Python 监督器，不在本轮替换桌面执行后端。

## 最初检查的 wheel SDK（历史记录）

- 本机 wheel 提供 `executorch/include` 头文件与 `share/cmake/executorch-config.cmake`。
- 当前 Windows 安装的 `executorch/lib` 没有独立运行时 `.lib/.dll`，只有 CMake 配置；不能仅凭头文件存在就声称独立 C++ 链接已准备完成。
- 安装包 CMake 文档明确区分独立运行库和 Python 扩展；后者依赖 CPython 符号，不能当作独立 C++ 链接目标。
- 后续已通过 `scripts/Build-AndroidRuntime.ps1` 构建对应版本的 Windows/Android 原生库。模型文件不等于运行库，仍分别核对版本与算子。

## 与现有调度器保持一致的契约

1. 一个会话独占一组 decoder 模块；不并行调用同一个会话。
2. 校验组件清单、全部 SHA256、上下文和 hidden/vocab 维度，才加载模型。
3. 视觉阶段输出 FP32 `[1,576,4096]`，复制保留特征后释放视觉模块，再加载文本组件，减少同时驻留内存。
4. token embedding 与视觉特征按原始提示词中的图像标记拼接。最多 32 token 一块预填充，每个层收到相同起始位置。
5. 成功会话重启把逻辑位置归零；发生原生错误后需要销毁并重新加载，不能继续使用可能只更新了一半的缓存。
6. 贪心生成、EOS、上下文满、停止与资源释放需要分别验证。取消优先放在块/层/生成 token 边界，避免强行结束应用中的其他线程。

建议 Rust 对上层只暴露会话、图片、问题、输出事件与取消；C++/Android 适配器管理模型句柄和张量生命周期。实际 UI 不显示缓存布局或导出细节。
