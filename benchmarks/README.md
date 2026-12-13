# 性能基准

| 测量范围 | 入口 | 能回答的问题 |
|---|---|---|
| 单算子 | [W4A8 布局](diagnose_navigation_w4a8_opt_20261130.py) · [DP4A](probe_navigation_w4a8_decode_dp4a_20261204.py) · [SiLU 融合](probe_navigation_w4a8_silu_a8_20261204.py) | 相同输入形状下，改变权重读取和计算方式能节省多少 GPU 时间？ |
| 固定请求 | [融合前后对照](run_navigation_w4a8_silu_fusion_fixed_20261204.py) · [计时结果](../reports/navigation_w4a8_silu_fusion_20261204.md) | 算子改动在完整模型中还有多少收益？ |
| 历史输入回放 | [请求回放](run_navigation_latency_replay_20261120.py) · [配对报告](../reports/navigation_latency_replay_native_oldnew_v1_audit_20261120.md) | 固定输入与生成长度后，系统调度和量化各自如何影响延迟？ |

回放时不向模拟器反馈动作。要核对导航质量，请看[闭环实验](../experiments/README.md)。部分探针需要 GPU、模型权重或历史日志，先查[运行条件](../docs/navigation_reproduction.md#准备历史运行目录)。
