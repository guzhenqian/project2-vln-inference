# 推理运行时

[服务入口](services/)负责选择模型、引擎和缓存配置。[模型映射](maps/)告诉 LMDeploy 使用哪个实现。当前目录保留各轮实现和接入代码。

1. [进程内执行](navigation_latency_inprocess_20261120.py#L79-L101)检查真实执行器。结合[调度探测](navigation_latency_schedule_probe_20261120.py)和 [343 条配对回放](../../reports/navigation_latency_replay_native_oldnew_v1_audit_20261120.md)，区分系统改动与更换权重的影响。
2. [W8A8 服务](services/serve_navigation_w8a8_20261207.py#L36-L85)绑定量化配方、图像复用开关与[自定义映射](maps/navigation_w8a8_model_map_20261207.py)。
3. [自定义投影](navigation_w8a8_runtime_20261207.py#L16-L33)将激活展平后交给 [Triton 内核](../kernels/navigation_w8a8_kernels_20261207.py#L57-L75)。[控制器](../../experiments/run_navigation_w8a8_20261207.py#L27-L42)核对执行器、CUDA Graph 和加载的投影数量。

[运行历史服务前准备独立副本](../../docs/navigation_reproduction.md#准备历史运行目录)
