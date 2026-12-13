# Qwen3-VL 单卡视觉语言导航推理优化

在 Habitat 模拟器里，智能体要根据一句路线指令和沿途图像走到目标。这个项目研究如何让 **SimpleVLN Qwen3-VL 4B RL** 在单张 **RTX 4070 Ti 12 GB** 上更快地做出下一步决策，同时保持导航成功率。

**[第一次读这个项目](docs/README.md)　·　[优化原理](docs/navigation_optimization.md)　·　[核心代码](src/README.md)　·　[完整结果](reports/README.md)　·　[复现指南](docs/navigation_reproduction.md)　·　[发布记录](https://github.com/guzhenqian/project2-vln-inference/releases/tag/vln-benchmarks-2026-12-12)**

## 核心实现

| 项目中实现的优化 | 直接读源码 | 实测与验证 |
|---|---|---|
| W8A8 按输入行数选择计算路径 | [Triton INT8 矩阵乘](src/kernels/navigation_w8a8_kernels_20261207.py#L9-L31) · [单 Token 点积](src/kernels/navigation_w8a8_kernels_20261207.py#L34-L51) · [DP4A 内联 PTX](src/kernels/navigation_w4a8_decode_dp4a_20261204.py#L22-L24) | [四例消融与百例对照](reports/navigation_w8a8_20261207.md) |
| W4A4 在 CUDA 中实现原生 INT4 矩阵乘 | [MMA 指令与 Warp 分工](src/kernels/navigation_w4a4_mma_20261206.cu#L17-L75) · [打包权重 Decode](src/kernels/navigation_w4a4_packed_decode_20261206.py) | [指令核验](reports/navigation_w4a4_pilot_20261206.md#固定输入内核筛选) · [导航质量](reports/navigation_w4a4_selected_same100_20261206.md) |
| W4A8 调整权重布局，融合门控与激活量化 | [权重预展开](src/kernels/navigation_w4a8_opt_kernels_20261130.py#L34-L49) · [Triton SiLU + A8](src/kernels/navigation_w4a8_silu_a8_fused_20261204.py#L11-L32) | [布局消融](reports/navigation_w4a8_kernel_diagnosis_20261130.md) · [融合前后对照](reports/navigation_w4a8_silu_fusion_20261204.md) |

[全部 GPU 内核与第三方算子适配](src/kernels/README.md) · [沿一次导航请求阅读源码](src/README.md) · [从配置追到实验结果](experiments/README.md)

## 同一批 100 个导航案例，哪些方案更快？

以第 5 批 FP16 的 66 次成功为门槛，第 7 批 10 种量化配置中，**GPTQ W8A8 和 AWQ W8A8 的单步延迟中位数最低**。两者分别成功 71 次和 70 次，单步延迟中位数较 FP16 低 **29.72%** 和 **29.34%**。

| 配置 | SR ↑ | SPL ↑ | 单步延迟 P50（秒）↓ | 单步延迟 P95（秒）↓ | 峰值显存（MiB）↓ |
|---|---:|---:|---:|---:|---:|
| [FP16 基线](reports/navigation_precision_newsystem_same100_20261201.md) | 66% | 0.5436 | 0.929 | 1.001 | 11726 |
| **[GPTQ W8A8](reports/navigation_w8a8_20261207.md)** | **71%** | 0.5800 | **0.653** | 0.767 | **9285** |
| **[AWQ W8A8](reports/navigation_w8a8_20261207.md)** | **70%** | 0.5796 | **0.656** | 0.772 | 9392 |
| [GPTQ W4A4](reports/navigation_w4a4_selected_same100_20261206.md) | 58% | 0.4935 | 0.498 | 0.641 | 9559 |
| [FP16 + DART 75%](reports/navigation_fp16_dart75_same100_20261207.md) | 72% | 0.5982 | 0.763 | 0.877 | 11810 |

SR 是任务成功率，SPL 同时考虑成功率和路径长短。P50 是中位数，P95 反映较慢请求的耗时。延迟按有效模型请求的 HTTP 往返时间统计，显存取评测窗口内约每 200 毫秒采样的整卡峰值。

GPTQ W4A4 最快，但比 FP16 少成功 8 例。保留 75% 视觉 Token 的 DART 成功数最高。以上是[固定开发子集](datasets/README.md)上的整套配置对比，包含历史图像复用等工程改动，尚未覆盖完整评测集或真实机器人。

## 一次决策的时间省在哪里？

一次请求可以包含 9 张图，平均只生成约 18 个 Token。模型先编码图像，再读取整段输入并预测首个 Token（Prefill），随后逐个生成剩余 Token（Decode）。模拟器执行动作后返回新的画面，模型继续决策。

![GPTQ W8A8 单步平均延迟从 835.05 降至 657.06 毫秒，主要节省在语言 Prefill 和视觉编码。](docs/assets/w8a8-latency.svg)

固定 **GPTQ W8A8 权重**，调整权重布局和计算内核、复用历史图像后，平均每步节省约 178 毫秒，其中语言 Prefill 节省约 98 毫秒，视觉编码节省约 72 毫秒。中位数从 0.839 秒降至 0.653 秒，降低 **22.22%**，100 例逐步输出和完整轨迹均与原版一致。[查看分阶段计时与验证方法](RELEASE_NOTES.md#单步时间省在哪里)

## 第一次运行，先在本地核对结果

只需要 Git 和 Python 3.10 或更新版本。以下命令使用 Python 标准库，无需显卡、模型权重或场景文件。

```bash
git clone https://github.com/guzhenqian/project2-vln-inference.git
cd project2-vln-inference
python -B checks/verify_w8a8_release.py
```

[脚本](checks/verify_w8a8_release.py)从 15,106 次有效请求复算四组 W8A8 指标。看到 `PASS: four published 100-case results and latency reductions verified.` 表示公开样本与汇总一致。逐步输出和轨迹比对需要原始运行日志。

## 仓库结构

| 代码与配置 | 评测与证据 |
|---|---|
| [GPU 内核](src/kernels/) · [权重量化](src/quantization/) · [推理运行时](src/runtime/) | [性能基准](benchmarks/) · [实验编排与分析](experiments/) |
| [视觉缓存与裁剪](src/vision/) · [闭环导航评测](src/evaluation/) | [单元测试](tests/) · [环境和结果检查](checks/) |
| [模型与实验配置](configs/) · [依赖与历史协议](setup/) · [启动脚本](scripts/) | [固定案例](datasets/) · [技术文档](docs/) · [实验报告](reports/) |

历史实验在运行时依赖原来的文件名和相对路径。离线复核可以直接执行。运行历史服务或实验前，先按[复现指南](docs/navigation_reproduction.md#准备历史运行目录)生成独立目录。

## 继续阅读

| 想了解什么 | 建议从这里开始 |
|---|---|
| 为什么优先优化 Prefill，怎样替换内核 | [从瓶颈到实现](docs/navigation_optimization.md) → [按功能找源码](src/README.md) |
| 各批实验有什么区别，如何核对结果 | [13 组结果和历次实验](reports/README.md) → [案例与校准数据](datasets/README.md) |
| 如何在 GPU 上运行 4B 导航 | [复现步骤](docs/navigation_reproduction.md) → [环境与配置](setup/README.md) → [服务与回放](scripts/README.md) |
| 如何启动早期的图片问答和视频演示 | [2B 演示指南](docs/demo_2b.md) → [FastAPI 与 Gradio 源码](Qwen3VL-main/README.md) |
