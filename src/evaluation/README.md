# 闭环导航评测

从[评测主循环](run_navigation_precision_diagnostic.py#L94-L165)进入[导航策略](simplevln_policy.py#L66-L82)。模型一次可以返回多个动作。模拟器逐步执行，只有实际向模型发出的请求才参与 HTTP 延迟统计。

- [环境接入](simplevln_env.py) · [动作格式检查](navigation_repair_output_gate.py) · [逐例视觉缓存边界](run_navigation_vision_evaluator_20261204.py)
- [百例名单与轨迹编号](../../datasets/README.md) · [结果汇总](../../experiments/analysis/summarize_navigation_w8a8_20261207.py) · [离线复算](../../checks/verify_w8a8_release.py)
- [回放页面](navigation_replay.html)与[回放服务](../../scripts/serve_navigation_replay.py)需要已有图像和日志。运行前先[准备历史运行目录](../../docs/navigation_reproduction.md#准备历史运行目录)。
