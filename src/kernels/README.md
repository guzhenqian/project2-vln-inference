# GPU 计算内核

[项目首页](../../README.md) · [运行时接入](../runtime/) · [性能基准](../../benchmarks/) · [实验选择](../../experiments/)

这里按权重与激活的位宽组织内核。以 W4A8 为例，W4 表示 4 位权重，A8 表示 8 位激活。要看模型怎样调用内核，可以先读各格式的入口。

| 目录 | 从哪里读起 | 关注的问题 |
|---|---|---|
| [w8a8/](w8a8/) | [linear](w8a8/linear.py#L57-L75) | 输入行数怎样决定执行矩阵乘还是单 Token 点积？ |
| [w4a8/](w4a8/) | [Prefill](w4a8/prefill.py) · [按组排列的 Decode](w4a8/group_major_decode.py) · [SiLU 融合](w4a8/silu_fusion.py) | 何时值得预展开权重，何时直接读打包数据？ |
| [w4a4/](w4a4/) | [投影分派](w4a4/linear.py#L151-L183) · [CUDA INT4](w4a4/int4_mma.cu) · [Decode](w4a4/packed_decode.py) | Prefill 和 Decode 如何共享打包权重？ |
| [w4a16/](w4a16/) | [原生内核调度](w4a16/native_launch.py) · [Marlin 适配](w4a16/marlin_adapter.py) | 保留原生 Prefill 时，怎样为单 Token 重排权重？ |
| [w8a16/](w8a16/) | [反量化与投影](w8a16/dequant_gemm.py) | 多行和单行如何选择反量化策略？ |
| [common/](common/) | [激活量化与分段归约](common/quantized_linear.py) | 哪些计算由多种格式共用？ |
| [experimental/](experimental/) | [早期打包实现](experimental/packed_linear.py) · [W4A8 候选](experimental/w4a8/) · [W4A16 候选](experimental/w4a16/) | 筛选时对比过哪些布局、解包和调度方案？ |

**运行历史实验**时，先按[复现指南](../../docs/navigation_reproduction.md#准备历史运行目录)生成独立副本。代码里的导入名和编译路径沿用实测版本，可在[内核路径对照表](../../setup/reproduction/kernel_paths.tsv)中按旧文件名反查源码。

## 先读 W8A8 的两条路径

从 [linear](w8a8/linear.py#L57-L75) 读起。输入是形状为 `[M, K]` 的激活，输出是 `[M, N]`。M 是本次前向参与计算的 Token 行数，K 和 N 分别为输入和输出通道数。原版和入选版都按 Token 将激活量化为有符号 INT8。

| 输入 | 实现 | 读代码时关注什么 |
|---|---|---|
| 多行 Prefill | [Triton 矩阵乘](w8a8/linear.py#L9-L31) | 比较 `T` 的两个分支。入选版在加载时[转置并翻转最高位](w8a8/linear.py#L53-L54)，使一个输出通道的 K 维连续。 |
| 单行 Decode | [专用点积](w8a8/linear.py#L34-L51) · [内联 PTX](w4a8/decode_dp4a.py#L22-L24) | 每组 128 个通道分成 32 组，每组 4 个字节。DP4A 同时用于点积和求激活和，后者用于校正非对称权重的零点。四个分段的中间结果最后归约。 |
| 安装与验证 | [数值对照](../runtime/navigation_w8a8_runtime_20261207.py#L36-L56) · [权重安装](../runtime/navigation_w8a8_runtime_20261207.py#L72-L95) | 对代表形状比较 FP16 输出位模式，抽取输出列与 CPU 参考值比对。144 个投影复用原权重存储。 |

W8A8 和 W4A8 共用 [`_dp4a`](w4a8/decode_dp4a.py#L22-L24)，两者在调用前后处理权重的方式不同。[W4A8 的打包路径](w4a8/group_major_decode.py#L35-L48)先解开 4 位权重并减去组零点。[W8A8](w8a8/linear.py#L41-L50)直接读取转换过的有符号字节，点积后再用激活和补回零点差。

[四例筛选](../../reports/navigation_w8a8_20261207.md#四例筛选)里，GPTQ 的内核加图像复用方案 P50 为 0.662 秒，宽分块方案为 0.714 秒。后者同时改变长输入 Prefill 的分块、线程束数量和 Decode 的输出通道数。这组对照支持选用当前组合，无法单独确定 Decode 每块 16 个通道最优。

[同权重百例对照](../../reports/navigation_w8a8_20261207.md#百例阶段时延)中，GPTQ 平均每次请求节省约 178 毫秒，其中语言 Prefill 少 98.41 毫秒，视觉编码少 72.41 毫秒，Decode 累计少 9.16 毫秒。Prefill、Decode 均含各自的输出层 Logits。这些是整套方案的阶段均值差，单项改动需另看消融。

## 按技术问题阅读

| 技术问题 | 核心实现 | 核验依据 |
|---|---|---|
| W4 怎样进入原生 INT4 矩阵乘？ | [CUDA Warp 分工及 `mma.sync`](w4a4/int4_mma.cu#L17-L75) · [共享布局 Decode](w4a4/packed_decode.py) | [反汇编检查与分块筛选](../../reports/navigation_w4a4_pilot_20261206.md#固定输入内核筛选) |
| 预展开和转置分别有什么影响？ | [权重展开](w4a8/prefill.py#L34-L49) · [多布局投影](w4a8/prefill.py#L78-L126) | [同配置四种布局对照](../../reports/navigation_w4a8_kernel_diagnosis_20261130.md#同配置布局对照) |
| Decode 如何直接读取打包 W4？ | [按量化组存储和点积](w4a8/group_major_decode.py#L15-L52) | [冷、热条件下的微测](../../reports/navigation_w4a8_decode_micro_20261204.md) |
| 融合后如何保留中间舍入？ | [Triton SiLU × up 与动态 A8](w4a8/silu_fusion.py#L11-L32) | [固定请求正反顺序对照](../../reports/navigation_w4a8_silu_fusion_20261204.md) |

## 第三方内核的接入与适配

- W4A16 使用 vLLM Marlin。项目实现了[重打包、零点和缩放排列](w4a16/marlin_adapter.py#L19-L42)，由 [LMDeploy 适配层](../runtime/navigation_w4a16_marlin_runtime_20261205.py)分派。
- W8A16 多行执行时使用[反量化和共享 FP16 工作区](w8a16/dequant_gemm.py#L57-L79)，通过 `torch.mm` 调用 cuBLAS。单行走[单独的归约内核](w8a16/dequant_gemm.py#L38-L55)。

各批次采用的具体配置见[实测报告](../../reports/README.md)和[冻结协议](../../setup/README.md)。
