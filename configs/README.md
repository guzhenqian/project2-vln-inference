# 模型与实验配置

| 用途 | 配置文件 |
|---|---|
| 单卡基线 | [模型清单](model-manifest.json) · [导航配置](navigation-baseline-profile.json) |
| 权重量化 | [AWQ W8](navigation-awq-w8-20261110.json) · [GPTQ W8](navigation-gptq-w8-20261110.json) · [多精度方案](navigation-precision-20261110.json) |
| 视觉 Token 压缩 | [DART 选位](navigation-dart-selection-learning-20261108.json) · [AWQ 与 DART](navigation-awq-dart-validation-plan-20261108.json) |
| 第二阶段 | [公共参数](navigation-stage2-common-20261109.json) · [执行配置](navigation-stage2-execution-20261109.json) |

这里保存模型配方和历史配置。查看一项结果实际用了哪些参数，请查[测量时的协议和入选记录](../setup/README.md)。文件内容保留原始路径，按[复现指南](../docs/navigation_reproduction.md#准备历史运行目录)生成副本后，配置在副本的 `setup/` 下。
