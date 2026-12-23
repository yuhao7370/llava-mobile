# Qwen3.5-0.8B 验证计划

用户授权获取官方小千问并尝试验证。本轮范围是下载、独立参考推理与 ExecuTorch 兼容性验证，不把未适配模型替换到现有 APK。保留已工作的 LLaVA 环境、模型、UI 和临时 QA 签名产物。

- 模型：`Qwen/Qwen3.5-0.8B`，固定 revision `2fc06364715b967f1860aea9cf38778875588b17`。逐文件验证 LFS SHA-256 / Git blob，检查 safetensors 索引与形状，记录实际存储参数量。
- E 盘独立 `.venv-qwen`：PyTorch CPU 2.14.0、Transformers 5.18.0。原 `.venv` 的 Transformers 5.0.0rc1 不认识 Qwen3.5，不能直接升级以免影响已验证的 LLaVA 路径。
- 资源：CPU 6 线程、低于正常优先级、保留 3GiB 系统内存，复用 Windows Job Object 限制和超时。用户此前已明确训练完成；旧仪表盘目前离线，记录真实 unknown 观测，仅在本次验证的 Policy 副本中取消“旧训练状态未知则拒绝”条件，不修改全局策略。初始验证不使用 GPU。
- 参考：中文文字、公共栈桥图的中文描述与材质追问、受控红/蓝图片；保存 prompt/token、图片哈希、回答、耗时和内存。这是少量功能样本，不作为正式中文/视觉准确率。
- 导出：固定 ExecuTorch 1.5.1 已有 Qwen3.5 的文本路径（FP32、静态形状、DeltaNet recurrent state）；按实际运行结果评估。视觉处理、图文拼接和现有手机 C ABI 需独立验证，不能从文本导出成功推断完整图文 APK 可用。
- 交付：原始模型清单、可复现脚本、环境锁定文件、参考结果、导出结果或具体阻塞原因，以及下一阶段接入建议。

来源：[官方模型](https://huggingface.co/Qwen/Qwen3.5-0.8B)、本机固定 ExecuTorch 源码 `examples/models/qwen3_5/README.md`。
