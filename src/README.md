# 导航推理代码导读

[项目首页](../README.md) · [优化原理](../docs/navigation_optimization.md) · [实验结果](../reports/README.md) · [复现指南](../docs/navigation_reproduction.md)

[GPU 内核](kernels/) · [离线量化](quantization/) · [推理运行时](runtime/) · [视觉处理](vision/) · [导航评测](evaluation/)

想看底层实现，可以直接从 [CUDA INT4 矩阵乘](kernels/navigation_w4a4_mma_20261206.cu#L17-L75) 和 [Triton W8A8 分派](kernels/navigation_w8a8_kernels_20261207.py#L57-L75) 开始。想理解这些内核如何参与一次导航，按下表阅读。

## 一条导航请求如何执行

| 步骤 | 读哪段代码 | 关注什么 |
|---|---|---|
| 1. 判断是否需要请求模型 | [评测主循环](evaluation/run_navigation_precision_diagnostic.py#L94-L142) · [导航策略](evaluation/simplevln_policy.py#L66-L82) | 模拟器返回观测。有待执行的动作时直接出队，否则使用路线指令、当前图像和历史观测请求新动作。 |
| 2. 载入模型和量化实现 | [W8A8 服务](runtime/services/serve_navigation_w8a8_20261207.py#L36-L85) · [模型适配](runtime/navigation_w8a8_runtime_20261207.py#L16-L56) | 查看 LMDeploy 如何绑定自定义实现，以及原版和优化版在哪里选择不同的计算路径。 |
| 3. 复用已处理的历史图像 | [案例边界](evaluation/run_navigation_vision_evaluator_20261204.py) · [JPEG 与预处理](vision/navigation_w4a8_jpeg_preprocess_next_20261204.py) · [视觉特征](vision/navigation_w4a16_visual_miss_20261205.py) | 每次重置环境时隔离缓存。符合复用条件的九图请求只上传并编码缺失图像，再按原顺序组装。 |
| 4. 计算线性层 | [权重布局与分派](kernels/navigation_w8a8_kernels_20261207.py#L53-L75) · [多行矩阵乘](kernels/navigation_w8a8_kernels_20261207.py#L9-L31) · [单行点积](kernels/navigation_w8a8_kernels_20261207.py#L34-L51) | 从 `linear` 看输入行数 `m`。入选版在 `m == 1` 时走专用点积，其余情况走矩阵乘。 |
| 5. 让模拟器执行动作 | [动作与轨迹记录](evaluation/run_navigation_precision_diagnostic.py#L111-L165) | 找到 `env.step(action)`，把这次输出与下一次观测连起来。成功与否由整条路线决定。 |

模型加载只在服务启动时发生。上表按阅读顺序组织，单次请求不会重新加载模型。

## 如何从实验追到数字

以 [W8A8 百例报告](../reports/navigation_w8a8_20261207.md) 为例，先读[固定名单与分组](../setup/reproduction/navigation_20261208/w8a8/protocol.json)，再选下面一个入口。

| 想了解的问题 | 入口 | 运行条件 |
|---|---|---|
| 四例初筛如何扩展到百例？ | [运行与分组](../experiments/run_navigation_w8a8_20261207.py#L116-L222) | 历史 GPU 环境、模型、场景与运行目录 |
| 如何检查各测量窗口并汇总？ | [原始记录汇总](../experiments/analysis/summarize_navigation_w8a8_20261207.py#L19-L100) | 本地逐例日志及运行记录 |
| 公开样本能否算回报告中的值？ | [统计函数](../checks/verify_w8a8_release.py#L36-L61) · [一致性校验](../checks/verify_w8a8_release.py#L62-L124) | 仅需 Python 3.10+ 标准库 |

在仓库根目录运行 `python -B checks/verify_w8a8_release.py` 即可执行最后一项。完整对照见[逐请求复核说明](../RELEASE_NOTES.md#不用-gpu-复核百例结果)。

## 按优化点查找实现

| 优化点 | 关键代码 | 评测依据 |
|---|---|---|
| 推理系统 | [进程内执行](runtime/navigation_latency_inprocess_20261120.py) · [调度探测](runtime/navigation_latency_schedule_probe_20261120.py) | [同输入配对回放](../reports/navigation_latency_replay_native_oldnew_v1_audit_20261120.md) |
| W4A8 | [权重预展开](runtime/navigation_w4a8_opt_runtime_20261130.py) · [Prefill](kernels/navigation_w4a8_opt_kernels_20261130.py) · [Decode](kernels/navigation_w4a8_decode_groupmajor_20261204.py) · [SiLU 融合](kernels/navigation_w4a8_silu_a8_fused_20261204.py) | [第一轮](../reports/navigation_w4a8_same100_20261201.md) · [第二轮](../reports/navigation_w4a8_winner100_20261205.md) |
| W4A16 | [Marlin 适配](kernels/navigation_w4a16_marlin_20261205.py) | [内核筛选](../reports/navigation_w4a16_latency_kernel_screen_20261205.md) · [百例](../reports/navigation_w4a16_selected_same100_20261206.md) |
| W4A4 | [INT4 矩阵乘](kernels/navigation_w4a4_mma_20261206.cu) · [压缩权重 Decode](kernels/navigation_w4a4_packed_decode_20261206.py) | [百例](../reports/navigation_w4a4_selected_same100_20261206.md) |
| W8A16 | [反量化工作区与调用](runtime/navigation_w8a16_runtime_20261207.py) · [专用内核](kernels/navigation_w8a16_kernels_20261207.py) | [百例](../reports/navigation_w8a16_20261207.md) |
| W8A8 | [AWQ](quantization/quantize_navigation_awq_w8_20261110.py) · [GPTQ](quantization/quantize_navigation_gptq_w8_20261110.py) · [运行时](runtime/navigation_w8a8_runtime_20261207.py) · [Triton 内核](kernels/navigation_w8a8_kernels_20261207.py) | [百例](../reports/navigation_w8a8_20261207.md) |
| FP16 + DART | [GPU 选择器](vision/navigation_fp16_dart75_selector_20261207.py#L11-L97) · [百例控制器](../experiments/run_fp16_dart75_same100_verified_20261207.py) | [百例](../reports/navigation_fp16_dart75_same100_20261207.md) |
| W4A16 与视觉 Token 压缩组合 | [模型服务](runtime/services/serve_navigation_combo_20261126.py) · [实验编排](../experiments/run_navigation_combo_20261126.py) | [150 例](../reports/navigation_combo150_summary_20261126.md) |

## 读懂文件名

`serve_` 启动服务，`run_` 编排实验或执行评测，`summarize_` 和 `export_` 汇总结果，`check_`、`audit_`、`verify_` 用来检查不同环节。部分检查需要模型、服务或历史日志，运行前请看对应[复现条件](../docs/navigation_reproduction.md)。

日期后缀标记实验版本。同一方案可能调用更早日期的共享模块。以每个实验的[归档清单](../setup/README.md)和调用关系为准。历史协议仍记录测量时的路径。运行时请先[准备独立目录](../docs/navigation_reproduction.md#准备历史运行目录)，让相对导入、子进程和校验器使用原布局。
