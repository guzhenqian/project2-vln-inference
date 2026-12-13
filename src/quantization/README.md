# 校准、量化与权重转换

[固定校准数据](../../datasets/README.md)包括 8 条训练轨迹的 32 个输入。量化阶段生成检查点，推理时由[运行时](../runtime/)选择激活精度和计算内核。

| 算法 | 量化配方 | 离线校准 | LMDeploy 格式转换 |
|---|---|---|---|
| AWQ W8 | [配置](../../configs/navigation-awq-w8-20261110.json) | [量化实现](quantize_navigation_awq_w8_20261110.py) | [转换实现](convert_navigation_awq_w8_20261110.py) |
| GPTQ W8 | [配置](../../configs/navigation-gptq-w8-20261110.json) | [量化实现](quantize_navigation_gptq_w8_20261110.py) | [转换实现](convert_navigation_gptq_w8_20261110.py) |
| AWQ W4 | [配置](../../configs/navigation-awq-learning-20261104.json) | [量化实现](quantize_navigation_awq_learning.py) | [转换实现](convert_navigation_awq_learning.py) |
| GPTQ W4 | [配置](../../configs/navigation-gptq-stage2-20261109.json) | [量化实现](quantize_navigation_gptq_stage2.py) | [转换实现](convert_navigation_gptq_stage2.py) |

同一算法的 W8A8 和 W8A16 可使用相同 W8 权重。对照 [W8A8 服务配方](../runtime/services/serve_navigation_w8a8_20261207.py#L18-L23)和[内核选择](../kernels/README.md)可以看到激活量化发生在哪一步。[环境与运行步骤](../../docs/navigation_reproduction.md#准备历史运行目录)
