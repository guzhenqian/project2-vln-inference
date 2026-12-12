# 导航推理优化发布说明 · 2026-12-12

[项目首页](README.md) · [全部实验与批次](reports/README.md) · [核心代码](checks/README.md) · [离线复核](#不用-gpu-复核百例结果)

**[GitHub Release · 从单卡部署到量化与视觉 Token 压缩](https://github.com/guzhenqian/project2-vln-inference/releases/tag/vln-benchmarks-2026-12-12)** 覆盖 2026 年 10 月 19 日至 12 月 12 日的项目历程。下文聚焦本次发布中可以直接用公开样本复算的 W8A8 对照。

本次整理截至 12 月 8 日的单卡实测，补充[优化过程与代码定位](docs/navigation_optimization.md)、W8A8 逐请求数据和离线复核脚本。沿用既有模型与实验记录，本次没有重新训练或新增 GPU 测试。

**下一轮组合验证优先选 GPTQ W8A8 和 AWQ W8A8。** 两种方案各自优化后，在固定 100 例中分别成功 71、70 例，单步延迟 P50 都低于 0.66 秒。GPTQ W4A4 的 P50 更低，达到 0.498 秒，但只成功 58 例。这里的取舍同时考虑了速度和任务完成情况。[全部入选方案](reports/README.md)

## W8A8 百例测试报告

同一算法的前后两版使用同一份 W8 权重、逐 Token 动态 A8、相同的推理系统和完整图像历史。优化前使用通用分块，优化后重排权重，按输入行数选择 Prefill 或单 Token Decode 内核，同时复用图像处理结果。四组均未压缩 Token。

测试使用 RTX 4070 Ti 12 GB 单卡和 SimpleVLN Qwen3-VL 4B RL。进程内 UniExecutor，调度间隔 2，完整 Prefill 上限 3,072，会话长度 4,096，batch、TP、DP 均为 1。视觉编码和 KV 保持 FP16，启用 Decode CUDA Graph，关闭前缀缓存。按原作者策略自然停止，每例最多 400 步。[推理和采样设置](reports/navigation_w8a8_20261207.md#实现与对照条件)

| 配置 | SR ↑ | SPL ↑ | 单步延迟 P50（秒）↓ | 单步延迟 P95（秒）↓ | 峰值显存（MiB）↓ |
|---|---:|---:|---:|---:|---:|
| AWQ W8A8 优化前 | 70% | 0.5796 | 0.840 | 0.948 | 9047 |
| AWQ W8A8 优化后 | 70% | 0.5796 | **0.656** | **0.772** | 9392 |
| GPTQ W8A8 优化前 | 71% | 0.5800 | 0.839 | 0.947 | 9155 |
| GPTQ W8A8 优化后 | 71% | 0.5800 | **0.653** | **0.767** | 9285 |

每行 100 例。SR 是成功率，SPL 按路径效率加权，失败记零。单步延迟取真实模型请求的 HTTP 往返时间，排除预热、收尾和沿用已解析动作的步骤。合并有效请求后做线性插值，用未舍入数据计算降幅。峰值显存取评测器启动至退出期间整卡约每 200 毫秒采样的最大值，含评测器两次预热。

- **AWQ** 每版 3,720 次有效请求。P50 降低 **21.81%**，P95 降低 **18.59%**，峰值显存增加 345 MiB。
- **GPTQ** 每版 3,833 次有效请求。P50 降低 **22.22%**，P95 降低 **19.01%**，峰值显存增加 130 MiB。P99 从 0.997 降至 0.835 秒，最慢一次从 2.927 增至 3.077 秒，仍有偶发慢请求。
- **逐例检查**　[原实验](reports/navigation_w8a8_20261207.md)核对了输出、动作和完整轨迹，两种权重各自前后均为 100/100 一致。按案例分别计算请求中位数，AWQ 和 GPTQ 各有 100/100 例下降。
- **筛选影响**　去掉筛选所用的 4 例后，AWQ 在其余 96 例中前后都成功 68 例，P50 降低 21.90%。GPTQ 前后都成功 69 例，P50 降低 22.27%。这 100 例来自反复使用的开发集，泛化能力仍需独立测试。

## 单步时间省在哪里

| 配置 | 平均返回 Token 数 | 视觉编码 | 语言 Prefill | Decode 累计（平均实际次数 × 单次均时） | 未细分净差额 | 单步总时延 |
|---|---:|---:|---:|---:|---:|---:|
| AWQ W8A8 优化前 | 17.9946 | 129.75 | 376.38 | 18.3801 × 12.5613 ≈ 230.88 | 98.63 | 835.64 |
| AWQ W8A8 优化后 | 17.9946 | 60.05 | 278.11 | 18.3801 × 12.0640 ≈ 221.74 | 99.24 | **659.13** |
| GPTQ W8A8 优化前 | 18.0097 | 129.86 | 376.64 | 18.3924 × 12.5629 ≈ 231.06 | 97.49 | 835.05 |
| GPTQ W8A8 优化后 | 18.0097 | 57.45 | 278.23 | 18.3924 × 12.0649 ≈ 221.90 | 99.48 | **657.06** |

时间均为毫秒，按有效请求取均值。Prefill、Decode 均含各自的输出层 Logits。首个输出 Token 的预测计入语言 Prefill，后续按实际 Decode 前向次数统计。未细分净差额由实测单步总时延减去视觉编码、语言 Prefill 和 Decode 累计得到。原报告的模型 Prefill 整段已包含视觉编码和语言 Prefill，不能重复相加。

按未舍入的均值计算，GPTQ 单步平均节省约 **178.00 毫秒**。其中语言 Prefill 少了 98.41 毫秒，视觉编码少了 72.41 毫秒，Decode 少了 9.16 毫秒，未细分净差额反而增加 1.98 毫秒。实际 Decode 次数没变。以上是阶段均值之差，单项改动的对照见[四例筛选](reports/navigation_w8a8_20261207.md#四例筛选)。

## 不用 GPU 复核百例结果

在仓库根目录运行以下命令。使用 Python 3.10 或更新版本，只依赖标准库。

```bash
python -B checks/verify_w8a8_release.py
```

[复核脚本](checks/verify_w8a8_release.py)按[固定名单](data/baseline/navigation_repair_20261112/original100.json)和[分批协议](setup/reproduction/navigation_20261208/w8a8/protocol.json)检查案例及轨迹编号，每组覆盖 4 + 6 × 16 例，无重复。它读取[逐请求样本](reports/w8a8_latency_samples_20261212.json)，输出四组百例及另外拆出的 96 例指标，核对百例结果和降幅与[已发布汇总](reports/project_progress_20261208.json)是否一致。成功时会打印 `PASS`。

公开样本保留每例得分、每次有效请求的秒数和各评测窗口的峰值。可以复算分位数、均值、得分和跨窗口峰值。样本未包含图像、生成文本、完整轨迹、GPU 事件或显存采样序列，不能单靠它重建逐步输出比对和阶段计时。本地另有原始明细时，脚本还会核对其 SHA256 和每条提取记录。

## 专项报告索引

| 想核对的结论 | 对照与证据 |
|---|---|
| 通用系统优化能省多少时间 | [固定输入更换执行器](reports/navigation_latency_ipc_screen_audit_v3_20261120.md) · [343 条配对回放](reports/navigation_latency_replay_native_oldnew_v1_audit_20261120.md) · [新系统九组百例](reports/navigation_precision_newsystem_same100_20261201.md) |
| W4A8 两轮的基线为何不同 | [权重布局微测](reports/navigation_w4a8_kernel_diagnosis_20261130.md) · [Prefill 优化百例](reports/navigation_w4a8_same100_20261201.md) · [Decode、融合与图像复用百例](reports/navigation_w4a8_winner100_20261205.md) |
| 其他格式的速度、显存和质量如何取舍 | [W4A16](reports/navigation_w4a16_selected_same100_20261206.md) · [W4A4](reports/navigation_w4a4_selected_same100_20261206.md) · [W8A16](reports/navigation_w8a16_20261207.md) · [W8A8](reports/navigation_w8a8_20261207.md) |
| 哪些视觉 Token 实验已完成 | [FP16＋DART 75% 百例](reports/navigation_fp16_dart75_same100_20261207.md) · [W4A16 与视觉 Token 压缩组合 150 例](reports/navigation_combo150_summary_20261126.md) |
| 如何检查或重跑 | [逐案例 CSV](reports/navigation_same100_cases_20261208.csv) · [环境、数据和实验入口](docs/navigation_reproduction.md) · [归档清单](setup/reproduction/navigation_20261208/archive_manifest.json) |

**待验证**　为 GPTQ W8A8 和 AWQ W8A8 各保留一个不压缩 Token 的对照，分别测量加入视觉 Token 压缩后的增量收益。已有 150 例组合使用 W4A16，不能据此推算 W8A8 的成功率或时延。
