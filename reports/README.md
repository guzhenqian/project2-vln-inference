# 导航实验结果与报告索引

[项目首页](../README.md) · [分批记录](#从部署到百例验证) · [复核数据](#按问题选择数据) · [代码索引](../checks/README.md) · [评测环境](../docs/navigation_reproduction.md)

## 同一批 100 例的结果

点击配置名可直接查看原报告。先看第 5 批 FP16 基线，再看第 7 批五种量化格式的入选版本，最后两行为单独评测的视觉 Token 压缩。数据截至 2026 年 12 月 8 日。

| 配置 | SR ↑ | SPL ↑ | 单步延迟 P50（秒）↓ | 单步延迟 P95（秒）↓ | 峰值显存（MiB）↓ |
|---|---:|---:|---:|---:|---:|
| [FP16 基线（第 5 批）](navigation_precision_newsystem_same100_20261201.md) | 66% | 0.5436 | 0.929 | 1.001 | 11726 |
| **[GPTQ W8A8](navigation_w8a8_20261207.md)** | 71% | 0.5800 | 0.653 | 0.767 | 9285 |
| **[AWQ W8A8](navigation_w8a8_20261207.md)** | 70% | 0.5796 | 0.656 | 0.772 | 9392 |
| [GPTQ W4A16](navigation_w4a16_selected_same100_20261206.md) | 69% | 0.5819 | 0.666 | 0.833 | 10127 |
| [AWQ W4A16](navigation_w4a16_selected_same100_20261206.md) | 63% | 0.5365 | 0.671 | 0.821 | 10189 |
| [GPTQ W4A8](navigation_w4a8_winner100_20261205.md) | 63% | 0.5487 | 0.513 | 0.624 | 11472 |
| [AWQ W4A8](navigation_w4a8_winner100_20261205.md) | 65% | 0.5599 | 0.515 | 0.617 | 11280 |
| [GPTQ W4A4](navigation_w4a4_selected_same100_20261206.md) | 58% | 0.4935 | 0.498 | 0.641 | 9559 |
| [AWQ W4A4](navigation_w4a4_selected_same100_20261206.md) | 53% | 0.4472 | 0.506 | 0.647 | 9768 |
| [GPTQ W8A16](navigation_w8a16_20261207.md) | 66% | 0.5437 | 0.776 | 0.889 | 10186 |
| [AWQ W8A16](navigation_w8a16_20261207.md) | 65% | 0.5445 | 0.778 | 0.889 | 10108 |
| [FP16 + DART 75% 原版](navigation_fp16_dart75_same100_20261207.md) | 72% | 0.5982 | 0.853 | 0.964 | 11858 |
| [FP16 + DART 75% 优化版](navigation_fp16_dart75_same100_20261207.md) | 72% | 0.5982 | 0.763 | 0.877 | 11810 |

每行使用[同一组开发案例](../datasets/README.md)，失败计入 SR 和 SPL。单步延迟合并正式模型请求的 HTTP 往返时间，排除预热、收尾和仅执行队列动作的步骤。峰值显存取评测窗口内约每 200 毫秒采样的整卡峰值。不同轮次可能复用同一条记录，不能把各行案例数相加当作独立样本数。

### 如何选择方案

- **任务成功率至少达到 FP16 的 66%**。在量化组中，GPTQ W8A8 和 AWQ W8A8 的 P50 最低，两组相差约 3 毫秒。GPTQ W4A16 的路径效率 SPL 最高。
- **只看中位延迟**。GPTQ W4A4 最快，代价是 100 例中比 FP16 少成功 8 例。AWQ W4A8 的 P95 最低，成功数比 FP16 少 1 例。
- **只压缩视觉 Token**。DART 75% 每张图保留 225/300 个视觉 Token。两版成功数均为 72，优化版 P50 降低 10.59%。[四例筛选](navigation_fp16_dart75_opt_20261207.md) · [百例对照](navigation_fp16_dart75_same100_20261207.md)

### 为什么同一个方案有多个降幅？

第 5 批 FP16 与第 7 批量化结果比较的是整套推理配置。要判断某项改动的收益，先看同权重、同口径的前后对照。百分比按未取整的实测值计算。

| 问题 | 对照与证据 |
|---|---|
| GPTQ W8A8 相对 FP16 有多快？ | [FP16](navigation_precision_newsystem_same100_20261201.md) 的 P50 为 0.929 秒，[GPTQ W8A8](navigation_w8a8_20261207.md) 为 0.653 秒，低 29.72%。其中也包含图像复用等变化。 |
| 保持 W8A8 权重不变，优化有多大用？ | [同一轮原版与优化版](../RELEASE_NOTES.md)中，GPTQ 的 P50 从 0.839 降至 0.653 秒，降低 22.22%。AWQ 降低 21.81%。两种权重各自的逐步输出与轨迹保持一致。 |
| W4A8 为什么有两次提速？ | AWQ 的 P50 先从 0.856 降到 0.667 秒，再降到 0.515 秒。依次看[权重预展开与 Prefill](navigation_w4a8_same100_20261201.md)和[单 Token 内核、算子融合与图像复用](navigation_w4a8_winner100_20261205.md)。 |
| 成功率不变能说明每例结果相同吗？ | [W8A16](navigation_w8a16_20261207.md) 的成功总数持平，AWQ 有 3 例由成功变失败，另 3 例由失败变成功。GPTQ 两个方向各有 1 例。 |

## 从部署到百例验证

批次按实验目的区分。少数任务后来补跑，文件名的日期可能早于最终完成日。历史进度文件保留当时状态，下表优先链接最终结果。

| 阶段 | 当时要解决的问题 | 主要报告 |
|---|---|---|
| 10 月 · 2B 部署 | 图片问答、视频送帧和停止判断是否可靠？ | [单帧与视频](baseline_report_20261024.md) · [提示词对照](navigation_prompt_v2_comparison_20261019.md) · [解析回退修复](fallback_stop_fix_20261019.md) |
| 第 1 批 · 150 例 | 单独量化、单独裁剪与两者组合的初步表现如何？ | [四组对照](navigation_abcd_same150_20261109.md) · [逐例结果](navigation_abcd_same150_20261109.json) · [DART 保留率](navigation_dart75_vs50_same150_20261109.md) |
| 第 2 批 · 100 例 | 统一执行方式后，哪些单项方案值得保留？ | [50 例初筛](navigation_stage2_same50_20261109.md) · [九组百例](navigation_stage2_same100_20261109.md) · [算法适配](navigation_algorithm_adaptation_log.md) |
| 第 3 批 · 初版量化 | 低位宽带来的显存收益能否转成时延收益？ | [初版九组与补测](navigation_precision_gptq_w8a16_completed_20261128.md) · [固定输入分段](navigation_quant_timing_20261110.md) |
| 第 4 批 · 量化修复 | 修复计算路径后，导航质量恢复了多少？ | [复测协议](navigation_repair_protocol_20261112.md) · [九组最终结果](navigation_repair_final_20261116.md) |
| 系统优化 | 执行器、进程通信与多余 Decode 分别影响什么？ | [固定输入对照](navigation_latency_system_confirmation_reverse_v1_audit_20261120.md) · [343 条配对回放](navigation_latency_replay_native_oldnew_v1_audit_20261120.md) · [综合分析](quantization_summary_20261121.md) |
| 组合实验 · 150 例 | W4A16 分别叠加 DART 或 SparseVLM 后怎么样？ | [四种组合与三个参照](navigation_combo150_summary_20261126.md) |
| 第 5 批 · 统一系统 | 在相同执行器和调度配置下，九组精度怎样比较？ | [新系统百例基线](navigation_precision_newsystem_same100_20261201.md) · [记录复用审计](navigation_reuse_audit_20261201.md) |
| 第 6 批 · W4A8 | 权重读取与矩阵分块如何影响长输入？ | [内核诊断](navigation_w4a8_kernel_diagnosis_20261130.md) · [Prefill 百例](navigation_w4a8_same100_20261201.md) |
| 第 7 批 · 分格式优化 | 在同一组导航任务上，各格式优化后的实际表现如何？ | [W4A8](navigation_w4a8_winner100_20261205.md) · [W4A16](navigation_w4a16_selected_same100_20261206.md) · [W4A4](navigation_w4a4_selected_same100_20261206.md) · [W8A16](navigation_w8a16_20261207.md) · [W8A8](navigation_w8a8_20261207.md) |
| 视觉 Token 专项 | 保留同样的 Token，如何降低筛选和重复编码开销？ | [FP16 + DART 75%](navigation_fp16_dart75_same100_20261207.md) |

第 1 批的模型执行方式和 Prefill 设置有差异，不能据此单独归因。第 2 批是单项筛选。后续 150 例组合用的是 W4A16，不能推算 W8A8 叠加 Token 压缩的效果。[完整发布记录与历史对照](https://github.com/guzhenqian/project2-vln-inference/releases/tag/vln-benchmarks-2026-12-12)

## 按问题选择数据

| 想核对的内容 | 对应文件 | 如何使用 |
|---|---|---|
| 各组实测指标与有效请求数 | [汇总 JSON](project_progress_20261208.json) | 在 `experiments` 中按实验、算法和版本查找。每项记录列出了源报告。 |
| 哪些案例成功，路径效率如何 | [逐案例 CSV](navigation_same100_cases_20261208.csv) | 固定轮次、配置和版本后，对 100 行的成功标记与 SPL 分别求平均。 |
| W8A8 中位数、P95、均值与峰值显存 | [逐请求样本](w8a8_latency_samples_20261212.json) · [复核脚本](../checks/verify_w8a8_release.py) | 合并各例的有效请求再取分位数。直接平均各例 P50 会得到不同的统计量。 |
| 推理配置和代码版本 | [12 月归档清单](../setup/reproduction/navigation_20261208/archive_manifest.json) · [11 月归档清单](../setup/reproduction/latency_20261120/archive_manifest.json) | 核对文件路径、哈希和测量条件。完整运行日志和授权场景需另行准备。 |

[返回项目首页](../README.md) · [如何理解各阶段耗时](../docs/navigation_optimization.md) · [如何重新运行](../docs/navigation_reproduction.md)
