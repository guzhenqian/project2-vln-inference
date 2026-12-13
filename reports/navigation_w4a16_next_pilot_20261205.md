# W4A16 同四例导航优化对比

> 本页脚注保留本地原始记录的相对路径。公开仓库提供实验报告，完整日志和逐请求明细留在实验机上。

全部方案使用案例 558、1164、591、1724，按同一份策略执行到自然结束或步数上限，每组保留失败案例。下表均以同期复测、同权重的原 W4A16 为基线。

设备为 RTX 4070 Ti 12 GB。SimpleVLN Qwen3-VL 4B 在 LMDeploy 0.11.1 上以单请求、进程内 UniExecutor 运行，AWQ、GPTQ 各用本组冻结的 W4 权重与 FP16 激活。各服务共用导航策略、视觉历史和 Token 预算。[项目硬件与模型记录](navigation_w4a16_optimization_method_20261112.md)

## 入选方案的独立复测

两次都评测案例 558、1164、591、1724。首次先运行同权重原版，复测先运行入选方案。已逐算法核对评测器窗口的起止时间与四例顺序。每个窗口分别按正式请求重算分位数和均值。

### AWQ W4A16

**入选方案为单 Token Marlin Decode＋GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存。** 两次运行的三项时延均缩短。首次 P50、P95、均值降幅分别为 +14.54%、+13.26%、+13.68%，复测分别为 +11.88%、+9.38%、+11.27%。

| 配置 | SR ↑ | SPL ↑ | 单步延迟 P50（秒）↓ | 单步延迟 P95（秒）↓ | 峰值显存（MiB）↓ |
|---|---:|---:|---:|---:|---:|
| 首次 · 同期基线 | 50% | 0.4827 | 0.769 | 0.893 | 7043 |
| 首次 · 单 Token Marlin Decode＋GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存 | 50% | 0.4993 | 0.657 | 0.774 | 9296 |
| 复测 · 单 Token Marlin Decode＋GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存 | 50% | 0.4993 | 0.665 | 0.797 | 9297 |
| 复测 · 同期基线 | 50% | 0.4827 | 0.754 | 0.879 | 7157 |

| 轮次 | 正式请求（原版 / 入选） | 原版 / 入选单步总时延均值（毫秒） | P50 / P95 / 均值降幅 | 保留原成功案例 | 原成功变失败 / 原失败变成功 | 输出 / 动作 / 轨迹一致（例） | 同输入请求 / 输出一致 |
|---|---:|---:|---:|---|---|---:|---:|
| 首次 | 273 / 266 | 773.44 / 667.67 | +14.54% / +13.26% / +13.68% | 591、1724 | 无 / 无 | 1 / 2 / 1 | 172 / 168 |
| 复测 | 273 / 266 | 760.67 / 674.97 | +11.88% / +9.38% / +11.27% | 591、1724 | 无 / 无 | 1 / 2 / 1 | 172 / 168 |

同配置两次运行之间，原版完整轨迹一致 4/4，入选方案一致 4/4。复测入选窗口[^local-1] · 复测原版窗口[^local-2]

| 同输入、同返回文本的请求 | 配对数 | 原版单步延迟 P50（秒）↓ | 入选单步延迟 P50（秒）↓ | P50 降幅 | 原版单步延迟 P95（秒）↓ | 入选单步延迟 P95（秒）↓ | P95 降幅 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 首次 | 168 | 0.769 | 0.660 | +14.15% | 0.905 | 0.786 | +13.10% |
| 复测 | 168 | 0.752 | 0.664 | +11.69% | 0.857 | 0.811 | +5.42% |

在同一权重和请求配置下，逐项匹配案例、轨迹编号、步号、完整请求文本、顺序一致的全部图像指纹、图像数、输入 Token 数与原始返回文本。两列时延均取自这组共同请求，其中已包含相应轮次原版与候选实际发生的 HTTP 耗时。

### GPTQ W4A16

**入选方案为单 Token Marlin Decode＋原 W4 门控连续写出＋GPU 视觉缓存与缺失图像上传。** 两次运行的三项时延均缩短。首次 P50、P95、均值降幅分别为 +16.08%、+12.55%、+14.59%，复测分别为 +14.12%、+8.04%、+13.41%。

| 配置 | SR ↑ | SPL ↑ | 单步延迟 P50（秒）↓ | 单步延迟 P95（秒）↓ | 峰值显存（MiB）↓ |
|---|---:|---:|---:|---:|---:|
| 首次 · 同期基线 | 50% | 0.3697 | 0.761 | 0.904 | 7211 |
| 首次 · 单 Token Marlin Decode＋原 W4 门控连续写出＋GPU 视觉缓存与缺失图像上传 | 50% | 0.3697 | 0.639 | 0.791 | 9392 |
| 复测 · 单 Token Marlin Decode＋原 W4 门控连续写出＋GPU 视觉缓存与缺失图像上传 | 50% | 0.3697 | 0.643 | 0.817 | 9385 |
| 复测 · 同期基线 | 50% | 0.3697 | 0.748 | 0.889 | 7157 |

| 轮次 | 正式请求（原版 / 入选） | 原版 / 入选单步总时延均值（毫秒） | P50 / P95 / 均值降幅 | 保留原成功案例 | 原成功变失败 / 原失败变成功 | 输出 / 动作 / 轨迹一致（例） | 同输入请求 / 输出一致 |
|---|---:|---:|---:|---|---|---:|---:|
| 首次 | 319 / 317 | 768.84 / 656.66 | +16.08% / +12.55% / +14.59% | 591、1724 | 无 / 无 | 2 / 3 / 2 | 204 / 202 |
| 复测 | 319 / 317 | 757.52 / 655.95 | +14.12% / +8.04% / +13.41% | 591、1724 | 无 / 无 | 2 / 3 / 2 | 204 / 202 |

同配置两次运行之间，原版完整轨迹一致 4/4，入选方案一致 4/4。复测入选窗口[^local-3] · 复测原版窗口[^local-4]

| 同输入、同返回文本的请求 | 配对数 | 原版单步延迟 P50（秒）↓ | 入选单步延迟 P50（秒）↓ | P50 降幅 | 原版单步延迟 P95（秒）↓ | 入选单步延迟 P95（秒）↓ | P95 降幅 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 首次 | 202 | 0.763 | 0.652 | +14.63% | 0.911 | 0.764 | +16.15% |
| 复测 | 202 | 0.752 | 0.658 | +12.47% | 0.902 | 0.819 | +9.20% |

在同一权重和请求配置下，逐项匹配案例、轨迹编号、步号、完整请求文本、顺序一致的全部图像指纹、图像数、输入 Token 数与原始返回文本。两列时延均取自这组共同请求，其中已包含相应轮次原版与候选实际发生的 HTTP 耗时。

## AWQ W4A16 首轮候选对比

**保留全部原成功案例时，兼顾单步延迟 P50、P95 和均值的方案为单 Token Marlin Decode＋GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存。** 三项降幅分别为 14.54%、13.26%、13.68%，峰值显存 9296 MiB。

**同时保持逐步输出、动作和完整轨迹一致时，兼顾单步延迟 P50、P95 和均值的方案为GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存。** 三项降幅分别为 8.69%、7.89%、8.05%，峰值显存 7205 MiB。

**四例中 P50 最低的是单 Token Marlin Decode＋23 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传。** 原成功案例全部保留，单步延迟 P50 从 0.769 秒降至 0.646 秒，降幅 16.06%。 P95 降幅 +4.11%，均值降幅 +13.52%，峰值显存从 7043 变为 11582 MiB。完整语义轨迹一致 1/4。

同样保留原成功案例的单 Token Marlin Decode＋12 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传少用 1122 MiB 峰值显存，P50 相差 10.27 毫秒，P95 为 0.822 秒。

若同时要求四例的每一步输出、动作及完整轨迹与基线一致，P50 最低的是36 层长 Prefill 门控融合＋GPU 视觉缓存与缺失图像上传，其 P50/P95 为 0.684/0.852 秒，峰值显存 10942 MiB。

相对同组基线，P50 降幅超过 10%，P95 降幅未超过 10%。

逐案例计算 P50 时，4/4 例耗时缩短，各例降幅为 558 +15.67%、1164 +16.37%、591 +17.41%、1724 +19.19%。

长尾方面，P99 从 0.943 变为 0.921 秒。基线最慢请求为 0.982 秒，此配置最慢请求为 0.972 秒（案例 1724，步骤 12）。逐步原始记录[^local-5]

| 配置 | SR ↑ | SPL ↑ | 单步延迟 P50（秒）↓ | 单步延迟 P95（秒）↓ | 峰值显存（MiB）↓ |
|---|---:|---:|---:|---:|---:|
| 单 Token Marlin Decode＋GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存 | 50% | 0.4993 | 0.657 | 0.774 | 9296 |
| GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存 | 50% | 0.4827 | 0.702 | 0.822 | 7205 |
| 单 Token Marlin Decode＋12 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传 | 50% | 0.4993 | 0.656 | 0.822 | 10460 |
| 单 Token Marlin Decode＋原 W4 门控连续写出＋GPU 视觉缓存与缺失图像上传 | 50% | 0.4993 | 0.658 | 0.835 | 9312 |
| 视觉与 JPEG 缓存 | 50% | 0.4827 | 0.716 | 0.851 | 7119 |
| 内核与缓存组合 | 50% | 0.4827 | 0.714 | 0.852 | 8882 |
| 36 层长 Prefill 门控融合＋GPU 视觉缓存与缺失图像上传 | 50% | 0.4827 | 0.684 | 0.852 | 10942 |
| 单 Token Marlin Decode＋23 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传 | 50% | 0.4993 | 0.646 | 0.856 | 11582 |
| 单 Token Marlin Decode | 50% | 0.4993 | 0.741 | 0.868 | 8794 |
| 同期基线 | 50% | 0.4827 | 0.769 | 0.893 | 7043 |
| 图像缓存＋快速预处理 | 50% | 0.4827 | 0.721 | 0.896 | 7231 |
| 语言内核优化 | 50% | 0.4827 | 0.768 | 0.861 | 8714 |

同期基线成功 2/4 例，案例编号为 591、1724。失败案例占基线正式请求的 241/273 次（88.3%），因此总体单步延迟较多反映这些较长轨迹的请求。

| 配置 | 成功数 | 保留的原成功案例 | 原成功变失败 | 原失败变成功 | 输出一致 / 动作一致 / 轨迹一致（例） | 同输入配对请求数 / 其中输出一致数 | P50 / P95 / 均值降幅 |
|---|---:|---|---|---|---:|---:|---:|
| 单 Token Marlin Decode＋GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存 | 2/4 | 591、1724 | 无 | 无 | 1 / 2 / 1 | 172 / 168 | +14.54% / +13.26% / +13.68% |
| GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存 | 2/4 | 591、1724 | 无 | 无 | 4 / 4 / 4 | 273 / 273 | +8.69% / +7.89% / +8.05% |
| 单 Token Marlin Decode＋12 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传 | 2/4 | 591、1724 | 无 | 无 | 1 / 2 / 1 | 172 / 168 | +14.72% / +7.88% / +13.33% |
| 单 Token Marlin Decode＋原 W4 门控连续写出＋GPU 视觉缓存与缺失图像上传 | 2/4 | 591、1724 | 无 | 无 | 1 / 2 / 1 | 172 / 168 | +14.41% / +6.49% / +12.33% |
| 视觉与 JPEG 缓存 | 2/4 | 591、1724 | 无 | 无 | 4 / 4 / 4 | 273 / 273 | +6.90% / +4.68% / +6.28% |
| 内核与缓存组合 | 2/4 | 591、1724 | 无 | 无 | 4 / 4 / 4 | 273 / 273 | +7.17% / +4.61% / +5.49% |
| 36 层长 Prefill 门控融合＋GPU 视觉缓存与缺失图像上传 | 2/4 | 591、1724 | 无 | 无 | 4 / 4 / 4 | 273 / 273 | +11.04% / +4.55% / +9.66% |
| 单 Token Marlin Decode＋23 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传 | 2/4 | 591、1724 | 无 | 无 | 1 / 2 / 1 | 172 / 168 | +16.06% / +4.11% / +13.52% |
| 单 Token Marlin Decode | 2/4 | 591、1724 | 无 | 无 | 1 / 2 / 1 | 172 / 168 | +3.74% / +2.72% / +3.60% |
| 图像缓存＋快速预处理 | 2/4 | 591、1724 | 无 | 无 | 4 / 4 / 4 | 273 / 273 | +6.34% / -0.42% / +5.50% |
| 语言内核优化 | 2/4 | 591、1724 | 无 | 无 | 4 / 4 / 4 | 273 / 273 | +0.14% / +3.55% / -0.81% |

单 Token Marlin Decode＋GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存的轨迹变化出现在案例 558、1164、1724。在完全相同的模型输入上，首次观察到不同输出的位置为案例558 的第 139 步、1164 的第 78 步、1724 的第 17 步。限定相同案例、步骤和模型输入后，配对请求的 P50/P95 降幅为 +14.31%/+12.89%。

单 Token Marlin Decode＋12 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传的轨迹变化出现在案例 558、1164、1724。在完全相同的模型输入上，首次观察到不同输出的位置为案例558 的第 139 步、1164 的第 78 步、1724 的第 17 步。限定相同案例、步骤和模型输入后，配对请求的 P50/P95 降幅为 +14.58%/+8.86%。

单 Token Marlin Decode＋原 W4 门控连续写出＋GPU 视觉缓存与缺失图像上传的轨迹变化出现在案例 558、1164、1724。在完全相同的模型输入上，首次观察到不同输出的位置为案例558 的第 139 步、1164 的第 78 步、1724 的第 17 步。限定相同案例、步骤和模型输入后，配对请求的 P50/P95 降幅为 +14.42%/+10.64%。

单 Token Marlin Decode＋23 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传的轨迹变化出现在案例 558、1164、1724。在完全相同的模型输入上，首次观察到不同输出的位置为案例558 的第 139 步、1164 的第 78 步、1724 的第 17 步。限定相同案例、步骤和模型输入后，配对请求的 P50/P95 降幅为 +15.85%/+5.20%。

单 Token Marlin Decode的轨迹变化出现在案例 558、1164、1724。在完全相同的模型输入上，首次观察到不同输出的位置为案例558 的第 139 步、1164 的第 78 步、1724 的第 17 步。限定相同案例、步骤和模型输入后，配对请求的 P50/P95 降幅为 +3.92%/+1.48%。

| 配置 | 平均返回 Token 数 | 视觉编码 | 语言 Prefill | Decode 累计（平均实际次数 × 单次均时） | 未细分净差额 | 单步总时延 |
|---|---:|---:|---:|---:|---:|---:|
| 单 Token Marlin Decode＋GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存 | 18.6241 | 63.39 | 340.70 | 19.0150 × 7.7208 ≈ 146.81 | 116.76 | 667.67 |
| GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存 | 18.5751 | 67.09 | 347.65 | 18.9890 × 9.7655 ≈ 185.44 | 110.98 | 711.16 |
| 单 Token Marlin Decode＋12 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传 | 18.6241 | 63.40 | 327.69 | 19.0150 × 7.7236 ≈ 146.86 | 132.38 | 670.34 |
| 单 Token Marlin Decode＋原 W4 门控连续写出＋GPU 视觉缓存与缺失图像上传 | 18.6241 | 63.46 | 332.40 | 19.0150 × 7.7372 ≈ 147.12 | 135.08 | 678.07 |
| 视觉与 JPEG 缓存 | 18.5751 | 66.36 | 347.57 | 18.9890 × 9.7520 ≈ 185.18 | 125.80 | 724.91 |
| 内核与缓存组合 | 18.5751 | 66.62 | 357.42 | 18.9890 × 9.2054 ≈ 174.80 | 132.11 | 730.95 |
| 36 层长 Prefill 门控融合＋GPU 视觉缓存与缺失图像上传 | 18.5751 | 65.99 | 319.54 | 18.9890 × 9.5919 ≈ 182.14 | 131.03 | 698.70 |
| 单 Token Marlin Decode＋23 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传 | 18.6241 | 63.60 | 323.65 | 19.0150 × 7.7294 ≈ 146.98 | 134.63 | 668.86 |
| 单 Token Marlin Decode | 18.6241 | 134.25 | 347.60 | 19.0150 × 7.9056 ≈ 150.33 | 113.45 | 745.63 |
| 同期基线 | 18.5751 | 134.92 | 349.52 | 18.9890 × 9.8096 ≈ 186.27 | 102.73 | 773.44 |
| 图像缓存＋快速预处理 | 18.5751 | 67.02 | 348.64 | 18.9890 × 9.7708 ≈ 185.54 | 129.73 | 730.93 |
| 语言内核优化 | 18.5751 | 134.29 | 357.47 | 18.9890 × 9.2122 ≈ 174.93 | 113.00 | 779.70 |

| 配置调整 | 调整前单步总时延（毫秒） | 调整后单步总时延（毫秒） | 节省时间（毫秒） |
|---|---:|---:|---:|
| 启用图像与预处理缓存 | 773.44 | 724.91 | +48.54 |
| 在原缓存上叠加 Decode 布局与短 Prefill 分块 | 724.91 | 730.95 | -6.04 |
| 在原缓存上启用快速预处理 | 724.91 | 730.93 | -6.02 |
| 在相同 Marlin 与 GPU 视觉路径上叠加 23 层长 Prefill 优化 | 667.67 | 668.86 | -1.19 |
| 在相同 Marlin 与 GPU 视觉路径上加入 12 层融合与其余层连续写出 | 667.67 | 670.34 | -2.67 |
| 在相同 Marlin 与 GPU 视觉路径上将融合范围由 12 层扩大到 23 层 | 670.34 | 668.86 | +1.48 |
| 在相同 GPU 视觉路径及原 Decode 上启用 36 层长 Prefill 门控融合 | 711.16 | 698.70 | +12.46 |

这里列出的每对配置均已核对四例的输出、动作及轨迹一致。单步总时延为各自窗口的请求均值。负值表示调整后的窗口更慢，数值也包含不同运行窗口之间的波动。

| 配置调整 | 成功数（前 → 后） | 原成功变失败 / 原失败变成功 | 输出 / 动作 / 轨迹一致（例） | 同输入请求 / 输出一致 | 同输入 P50 / P95 降幅 | 峰值显存增量（MiB） |
|---|---:|---|---:|---:|---:|---:|
| 保留原 Decode，加入 36 层长 Prefill 门控融合 | 2 → 2 | 无 / 无 | 4 / 4 / 4 | 273 / 273 | +2.57% / -3.63% | +3737 |
| 在纯 Marlin 上加入同一套视觉及输入处理优化 | 2 → 2 | 无 / 无 | 4 / 4 / 4 | 266 / 266 | +11.22% / +10.83% | +502 |
| 在相同视觉与输入处理配置下改用 Marlin Decode | 2 → 2 | 无 / 无 | 1 / 2 / 1 | 172 / 168 | +6.42% / +4.71% | +2091 |
| 在纯 Marlin 上同时加入视觉处理和分层 Prefill 优化 | 2 → 2 | 无 / 无 | 4 / 4 / 4 | 266 / 266 | +12.80% / +1.43% | +2788 |
| 保持 Marlin 及视觉配置，仅加入分层长 Prefill 优化 | 2 → 2 | 无 / 无 | 4 / 4 / 4 | 266 / 266 | +1.77% / -10.54% | +2286 |
| 保持 Marlin 及视觉配置，加入 12 层融合与其余层连续写出 | 2 → 2 | 无 / 无 | 4 / 4 / 4 | 266 / 266 | +0.21% / -6.20% | +1164 |
| 保持 Marlin 及视觉配置，从 12 层融合扩展到 23 层 | 2 → 2 | 无 / 无 | 4 / 4 / 4 | 266 / 266 | +1.57% / -4.09% | +1122 |
| 保留原 W4 门控及 Marlin，仅将 36 层原生 SiLU 结果连续写出 | 2 → 2 | 无 / 无 | 4 / 4 / 4 | 266 / 266 | -0.15% / -7.80% | +16 |
| 保持 Marlin、视觉及连续写出，加入 12 层门控融合 | 2 → 2 | 无 / 无 | 4 / 4 / 4 | 266 / 266 | +0.36% / +1.49% | +1148 |
| 保持 Marlin、视觉及连续写出，加入 23 层门控融合 | 2 → 2 | 无 / 无 | 4 / 4 / 4 | 266 / 266 | +1.92% / -2.55% | +2270 |

同输入配对要求案例、步骤、请求文本、图像指纹及输入 Token 数同时相同。各行分别以调整前配置的成功案例检查得失。

在同一 Marlin 与视觉路径上增加 23 层融合后，每个请求的语言 Prefill 节省 +17.05 毫秒，未细分净差额节省 -17.87 毫秒，实测单步总时延均值节省 -1.19 毫秒。

在同一 Marlin 与视觉路径上增加 12 层融合后，每个请求的语言 Prefill 节省 +13.01 毫秒，未细分净差额节省 -15.62 毫秒，实测单步总时延均值节省 -2.67 毫秒。


原始窗口及检查回执如下。

- 单 Token Marlin Decode＋GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存，266 个正式模型请求。九图请求实际上传 843/2313 个图像槽，少传 10.09 GiB 像素数据。语言内核额外常驻 1801.23 MiB，整卡采样峰值见上表。窗口结果[^local-6] · Marlin Decode 路由[^local-7] · 缺失图像上传[^local-8] · 缓存验证[^local-9] · 快速预处理[^local-10]
- GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存，273 个正式模型请求。九图请求实际上传 902/2376 个图像槽，少传 10.12 GiB 像素数据。窗口结果[^local-11] · 缓存验证[^local-12] · 缺失图像上传[^local-13] · 快速预处理[^local-14]
- 单 Token Marlin Decode＋12 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传，266 个正式模型请求。九图请求实际上传 843/2313 个图像槽，少传 10.09 GiB 像素数据。语言内核额外常驻 2941.23 MiB，整卡采样峰值见上表。窗口结果[^local-15] · Marlin 与 12 层 Prefill 路由[^local-16] · 缺失图像上传[^local-17] · 缓存验证[^local-18] · 快速预处理[^local-19]
- 单 Token Marlin Decode＋原 W4 门控连续写出＋GPU 视觉缓存与缺失图像上传，266 个正式模型请求。九图请求实际上传 843/2313 个图像槽，少传 10.09 GiB 像素数据。语言内核额外常驻 1801.23 MiB，整卡采样峰值见上表。窗口结果[^local-20] · Marlin 与原 W4 门控连续写出路由[^local-21] · 缺失图像上传[^local-22] · 缓存验证[^local-23] · 快速预处理[^local-24]
- 视觉与 JPEG 缓存，273 个正式模型请求。窗口结果[^local-25] · 缓存验证[^local-26]
- 内核与缓存组合，273 个正式模型请求。Decode 权重重排额外常驻 1732.50 MiB。窗口结果[^local-27] · 144 个投影的数值验证[^local-28] · 缓存验证[^local-29]
- 36 层长 Prefill 门控融合＋GPU 视觉缓存与缺失图像上传，273 个正式模型请求。九图请求实际上传 902/2376 个图像槽，少传 10.12 GiB 像素数据。语言内核额外常驻 3420.00 MiB，整卡采样峰值见上表。窗口结果[^local-30] · 36 层 Prefill 门控融合验证[^local-31] · 缺失图像上传[^local-32] · 缓存验证[^local-33] · 快速预处理[^local-34]
- 单 Token Marlin Decode＋23 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传，266 个正式模型请求。九图请求实际上传 843/2313 个图像槽，少传 10.09 GiB 像素数据。语言内核额外常驻 3986.23 MiB，整卡采样峰值见上表。窗口结果[^local-35] · Marlin 与 23 层 Prefill 路由[^local-36] · 缺失图像上传[^local-37] · 缓存验证[^local-38] · 快速预处理[^local-39]
- 单 Token Marlin Decode，266 个正式模型请求。语言内核额外常驻 1801.23 MiB，整卡采样峰值见上表。窗口结果[^local-40] · Marlin Decode 路由[^local-41]
- 同期基线，273 个正式模型请求。窗口结果[^local-42]
- 图像缓存＋快速预处理，273 个正式模型请求。窗口结果[^local-43] · 缓存验证[^local-44] · 快速预处理[^local-45]
- 语言内核优化，273 个正式模型请求。Decode 权重重排额外常驻 1732.50 MiB。窗口结果[^local-46] · 144 个投影的数值验证[^local-47]

## GPTQ W4A16 首轮候选对比

**保留全部原成功案例时，兼顾单步延迟 P50、P95 和均值的方案为单 Token Marlin Decode＋原 W4 门控连续写出＋GPU 视觉缓存与缺失图像上传。** 三项降幅分别为 16.08%、12.55%、14.59%，峰值显存 9392 MiB。

**同时保持逐步输出、动作和完整轨迹一致时，兼顾单步延迟 P50、P95 和均值的方案为36 层长 Prefill 门控融合＋GPU 视觉缓存与缺失图像上传。** 三项降幅分别为 12.72%、11.24%、12.03%，峰值显存 10983 MiB。

在三项时延都下降超过 10% 的方案中，单 Token Marlin Decode＋GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存的实测峰值显存最低，为 9369 MiB。

**四例中 P50 最低的是单 Token Marlin Decode＋23 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传。** 原成功案例全部保留，单步延迟 P50 从 0.761 秒降至 0.631 秒，降幅 17.12%。 P95 降幅 +10.82%，均值降幅 +15.92%，峰值显存从 7211 变为 11589 MiB。完整语义轨迹一致 2/4。

同样保留原成功案例的单 Token Marlin Decode＋12 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传少用 1056 MiB 峰值显存，P50 相差 6.04 毫秒，P95 为 0.791 秒。

若同时要求四例的每一步输出、动作及完整轨迹与基线一致，P50 最低的是36 层长 Prefill 门控融合＋GPU 视觉缓存与缺失图像上传，其 P50/P95 为 0.664/0.803 秒，峰值显存 10983 MiB。

相对同组基线，P50 降幅超过 10%，P95 降幅超过 10%。

逐案例计算 P50 时，4/4 例耗时缩短，各例降幅为 558 +18.55%、1164 +14.05%、591 +18.29%、1724 +15.43%。

长尾方面，P99 从 0.945 变为 0.882 秒。基线最慢请求为 0.965 秒，此配置最慢请求为 1.045 秒（案例 558，步骤 218）。逐步原始记录[^local-48]

| 配置 | SR ↑ | SPL ↑ | 单步延迟 P50（秒）↓ | 单步延迟 P95（秒）↓ | 峰值显存（MiB）↓ |
|---|---:|---:|---:|---:|---:|
| 单 Token Marlin Decode＋GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存 | 50% | 0.3697 | 0.643 | 0.806 | 9369 |
| GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存 | 50% | 0.3697 | 0.676 | 0.823 | 7149 |
| 单 Token Marlin Decode＋12 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传 | 50% | 0.3697 | 0.637 | 0.791 | 10533 |
| 单 Token Marlin Decode＋原 W4 门控连续写出＋GPU 视觉缓存与缺失图像上传 | 50% | 0.3697 | 0.639 | 0.791 | 9392 |
| 视觉与 JPEG 缓存 | 50% | 0.3697 | 0.693 | 0.826 | 7177 |
| 内核与缓存组合 | 50% | 0.3697 | 0.697 | 0.812 | 9052 |
| 36 层长 Prefill 门控融合＋GPU 视觉缓存与缺失图像上传 | 50% | 0.3697 | 0.664 | 0.803 | 10983 |
| 单 Token Marlin Decode＋23 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传 | 50% | 0.3697 | 0.631 | 0.806 | 11589 |
| 单 Token Marlin Decode | 50% | 0.3697 | 0.732 | 0.870 | 8790 |
| 同期基线 | 50% | 0.3697 | 0.761 | 0.904 | 7211 |
| 图像缓存＋快速预处理 | 50% | 0.3697 | 0.700 | 0.807 | 7319 |
| 语言内核优化 | 50% | 0.3697 | 0.764 | 0.913 | 8722 |

同期基线成功 2/4 例，案例编号为 591、1724。失败案例占基线正式请求的 263/319 次（82.4%），因此总体单步延迟较多反映这些较长轨迹的请求。

| 配置 | 成功数 | 保留的原成功案例 | 原成功变失败 | 原失败变成功 | 输出一致 / 动作一致 / 轨迹一致（例） | 同输入配对请求数 / 其中输出一致数 | P50 / P95 / 均值降幅 |
|---|---:|---|---|---|---:|---:|---:|
| 单 Token Marlin Decode＋GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存 | 2/4 | 591、1724 | 无 | 无 | 2 / 3 / 2 | 204 / 202 | +15.58% / +10.89% / +14.63% |
| GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存 | 2/4 | 591、1724 | 无 | 无 | 4 / 4 / 4 | 319 / 319 | +11.16% / +9.03% / +10.59% |
| 单 Token Marlin Decode＋12 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传 | 2/4 | 591、1724 | 无 | 无 | 2 / 3 / 2 | 204 / 202 | +16.32% / +12.53% / +15.71% |
| 单 Token Marlin Decode＋原 W4 门控连续写出＋GPU 视觉缓存与缺失图像上传 | 2/4 | 591、1724 | 无 | 无 | 2 / 3 / 2 | 204 / 202 | +16.08% / +12.55% / +14.59% |
| 视觉与 JPEG 缓存 | 2/4 | 591、1724 | 无 | 无 | 4 / 4 / 4 | 319 / 319 | +8.97% / +8.62% / +8.55% |
| 内核与缓存组合 | 2/4 | 591、1724 | 无 | 无 | 4 / 4 / 4 | 319 / 319 | +8.47% / +10.17% / +8.47% |
| 36 层长 Prefill 门控融合＋GPU 视觉缓存与缺失图像上传 | 2/4 | 591、1724 | 无 | 无 | 4 / 4 / 4 | 319 / 319 | +12.72% / +11.24% / +12.03% |
| 单 Token Marlin Decode＋23 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传 | 2/4 | 591、1724 | 无 | 无 | 2 / 3 / 2 | 204 / 202 | +17.12% / +10.82% / +15.92% |
| 单 Token Marlin Decode | 2/4 | 591、1724 | 无 | 无 | 2 / 3 / 2 | 204 / 202 | +3.85% / +3.81% / +3.76% |
| 图像缓存＋快速预处理 | 2/4 | 591、1724 | 无 | 无 | 4 / 4 / 4 | 319 / 319 | +8.07% / +10.71% / +7.99% |
| 语言内核优化 | 2/4 | 591、1724 | 无 | 无 | 4 / 4 / 4 | 319 / 319 | -0.32% / -0.95% / -0.57% |

单 Token Marlin Decode＋GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存的轨迹变化出现在案例 558、1164。在完全相同的模型输入上，首次观察到不同输出的位置为案例558 的第 131 步、1164 的第 164 步。限定相同案例、步骤和模型输入后，配对请求的 P50/P95 降幅为 +13.82%/+10.38%。

单 Token Marlin Decode＋12 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传的轨迹变化出现在案例 558、1164。在完全相同的模型输入上，首次观察到不同输出的位置为案例558 的第 131 步、1164 的第 164 步。限定相同案例、步骤和模型输入后，配对请求的 P50/P95 降幅为 +14.22%/+12.79%。

单 Token Marlin Decode＋原 W4 门控连续写出＋GPU 视觉缓存与缺失图像上传的轨迹变化出现在案例 558、1164。在完全相同的模型输入上，首次观察到不同输出的位置为案例558 的第 131 步、1164 的第 164 步。限定相同案例、步骤和模型输入后，配对请求的 P50/P95 降幅为 +14.61%/+16.25%。

单 Token Marlin Decode＋23 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传的轨迹变化出现在案例 558、1164。在完全相同的模型输入上，首次观察到不同输出的位置为案例558 的第 131 步、1164 的第 164 步。限定相同案例、步骤和模型输入后，配对请求的 P50/P95 降幅为 +15.51%/+11.74%。

单 Token Marlin Decode的轨迹变化出现在案例 558、1164。在完全相同的模型输入上，首次观察到不同输出的位置为案例558 的第 131 步、1164 的第 164 步。限定相同案例、步骤和模型输入后，配对请求的 P50/P95 降幅为 +3.30%/+3.67%。

| 配置 | 平均返回 Token 数 | 视觉编码 | 语言 Prefill | Decode 累计（平均实际次数 × 单次均时） | 未细分净差额 | 单步总时延 |
|---|---:|---:|---:|---:|---:|---:|
| 单 Token Marlin Decode＋GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存 | 18.1136 | 52.62 | 341.54 | 18.4543 × 7.7331 ≈ 142.71 | 119.47 | 656.33 |
| GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存 | 18.0878 | 53.35 | 348.11 | 18.4263 × 9.7517 ≈ 179.69 | 106.26 | 687.40 |
| 单 Token Marlin Decode＋12 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传 | 18.1136 | 53.13 | 328.43 | 18.4543 × 7.7303 ≈ 142.66 | 123.85 | 648.08 |
| 单 Token Marlin Decode＋原 W4 门控连续写出＋GPU 视觉缓存与缺失图像上传 | 18.1136 | 52.58 | 333.40 | 18.4543 × 7.7455 ≈ 142.94 | 127.74 | 656.66 |
| 视觉与 JPEG 缓存 | 18.0878 | 53.99 | 349.46 | 18.4263 × 9.7736 ≈ 180.09 | 119.55 | 703.10 |
| 内核与缓存组合 | 18.0878 | 54.34 | 357.93 | 18.4263 × 9.2358 ≈ 170.18 | 121.31 | 703.76 |
| 36 层长 Prefill 门控融合＋GPU 视觉缓存与缺失图像上传 | 18.0878 | 53.05 | 322.15 | 18.4263 × 9.6617 ≈ 178.03 | 123.12 | 676.35 |
| 单 Token Marlin Decode＋23 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传 | 18.1136 | 53.13 | 324.19 | 18.4543 × 7.7271 ≈ 142.60 | 126.49 | 646.41 |
| 单 Token Marlin Decode | 18.1136 | 134.53 | 348.43 | 18.4543 × 7.8899 ≈ 145.60 | 111.37 | 739.93 |
| 同期基线 | 18.0878 | 134.45 | 348.66 | 18.4263 × 9.7716 ≈ 180.05 | 105.67 | 768.84 |
| 图像缓存＋快速预处理 | 18.0878 | 54.17 | 349.68 | 18.4263 × 9.7819 ≈ 180.24 | 123.34 | 707.43 |
| 语言内核优化 | 18.0878 | 134.60 | 358.06 | 18.4263 × 9.2251 ≈ 169.99 | 110.59 | 773.24 |

| 配置调整 | 调整前单步总时延（毫秒） | 调整后单步总时延（毫秒） | 节省时间（毫秒） |
|---|---:|---:|---:|
| 启用图像与预处理缓存 | 768.84 | 703.10 | +65.75 |
| 在原缓存上叠加 Decode 布局与短 Prefill 分块 | 703.10 | 703.76 | -0.66 |
| 在原缓存上启用快速预处理 | 703.10 | 707.43 | -4.33 |
| 在相同 Marlin 与 GPU 视觉路径上叠加 23 层长 Prefill 优化 | 656.33 | 646.41 | +9.92 |
| 在相同 Marlin 与 GPU 视觉路径上加入 12 层融合与其余层连续写出 | 656.33 | 648.08 | +8.25 |
| 在相同 Marlin 与 GPU 视觉路径上将融合范围由 12 层扩大到 23 层 | 648.08 | 646.41 | +1.67 |
| 在相同 GPU 视觉路径及原 Decode 上启用 36 层长 Prefill 门控融合 | 687.40 | 676.35 | +11.06 |

这里列出的每对配置均已核对四例的输出、动作及轨迹一致。单步总时延为各自窗口的请求均值。负值表示调整后的窗口更慢，数值也包含不同运行窗口之间的波动。

| 配置调整 | 成功数（前 → 后） | 原成功变失败 / 原失败变成功 | 输出 / 动作 / 轨迹一致（例） | 同输入请求 / 输出一致 | 同输入 P50 / P95 降幅 | 峰值显存增量（MiB） |
|---|---:|---|---:|---:|---:|---:|
| 保留原 Decode，加入 36 层长 Prefill 门控融合 | 2 → 2 | 无 / 无 | 4 / 4 / 4 | 319 / 319 | +1.75% / +2.43% | +3834 |
| 在纯 Marlin 上加入同一套视觉及输入处理优化 | 2 → 2 | 无 / 无 | 4 / 4 / 4 | 317 / 317 | +12.20% / +7.36% | +579 |
| 在相同视觉与输入处理配置下改用 Marlin Decode | 2 → 2 | 无 / 无 | 2 / 3 / 2 | 204 / 202 | +4.74% / +2.38% | +2220 |
| 在纯 Marlin 上同时加入视觉处理和分层 Prefill 优化 | 2 → 2 | 无 / 无 | 4 / 4 / 4 | 317 / 317 | +13.80% / +7.29% | +2799 |
| 保持 Marlin 及视觉配置，仅加入分层长 Prefill 优化 | 2 → 2 | 无 / 无 | 4 / 4 / 4 | 317 / 317 | +1.81% / -0.08% | +2220 |
| 保持 Marlin 及视觉配置，加入 12 层融合与其余层连续写出 | 2 → 2 | 无 / 无 | 4 / 4 / 4 | 317 / 317 | +0.87% / +1.84% | +1164 |
| 保持 Marlin 及视觉配置，从 12 层融合扩展到 23 层 | 2 → 2 | 无 / 无 | 4 / 4 / 4 | 317 / 317 | +0.95% / -1.96% | +1056 |
| 保留原 W4 门控及 Marlin，仅将 36 层原生 SiLU 结果连续写出 | 2 → 2 | 无 / 无 | 4 / 4 / 4 | 317 / 317 | +0.59% / +1.86% | +23 |
| 保持 Marlin、视觉及连续写出，加入 12 层门控融合 | 2 → 2 | 无 / 无 | 4 / 4 / 4 | 317 / 317 | +0.29% / -0.02% | +1141 |
| 保持 Marlin、视觉及连续写出，加入 23 层门控融合 | 2 → 2 | 无 / 无 | 4 / 4 / 4 | 317 / 317 | +1.23% / -1.98% | +2197 |

同输入配对要求案例、步骤、请求文本、图像指纹及输入 Token 数同时相同。各行分别以调整前配置的成功案例检查得失。

在同一 Marlin 与视觉路径上增加 23 层融合后，每个请求的语言 Prefill 节省 +17.35 毫秒，未细分净差额节省 -7.03 毫秒，实测单步总时延均值节省 +9.92 毫秒。

在同一 Marlin 与视觉路径上增加 12 层融合后，每个请求的语言 Prefill 节省 +13.10 毫秒，未细分净差额节省 -4.39 毫秒，实测单步总时延均值节省 +8.25 毫秒。


原始窗口及检查回执如下。

- 单 Token Marlin Decode＋GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存，317 个正式模型请求。九图请求实际上传 809/2772 个图像槽，少传 13.48 GiB 像素数据。语言内核额外常驻 1801.23 MiB，整卡采样峰值见上表。窗口结果[^local-49] · Marlin Decode 路由[^local-50] · 缺失图像上传[^local-51] · 缓存验证[^local-52] · 快速预处理[^local-53]
- GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存，319 个正式模型请求。九图请求实际上传 815/2790 个图像槽，少传 13.56 GiB 像素数据。窗口结果[^local-54] · 缓存验证[^local-55] · 缺失图像上传[^local-56] · 快速预处理[^local-57]
- 单 Token Marlin Decode＋12 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传，317 个正式模型请求。九图请求实际上传 809/2772 个图像槽，少传 13.48 GiB 像素数据。语言内核额外常驻 2941.23 MiB，整卡采样峰值见上表。窗口结果[^local-58] · Marlin 与 12 层 Prefill 路由[^local-59] · 缺失图像上传[^local-60] · 缓存验证[^local-61] · 快速预处理[^local-62]
- 单 Token Marlin Decode＋原 W4 门控连续写出＋GPU 视觉缓存与缺失图像上传，317 个正式模型请求。九图请求实际上传 809/2772 个图像槽，少传 13.48 GiB 像素数据。语言内核额外常驻 1801.23 MiB，整卡采样峰值见上表。窗口结果[^local-63] · Marlin 与原 W4 门控连续写出路由[^local-64] · 缺失图像上传[^local-65] · 缓存验证[^local-66] · 快速预处理[^local-67]
- 视觉与 JPEG 缓存，319 个正式模型请求。窗口结果[^local-68] · 缓存验证[^local-69]
- 内核与缓存组合，319 个正式模型请求。Decode 权重重排额外常驻 1732.50 MiB。窗口结果[^local-70] · 144 个投影的数值验证[^local-71] · 缓存验证[^local-72]
- 36 层长 Prefill 门控融合＋GPU 视觉缓存与缺失图像上传，319 个正式模型请求。九图请求实际上传 815/2790 个图像槽，少传 13.56 GiB 像素数据。语言内核额外常驻 3420.00 MiB，整卡采样峰值见上表。窗口结果[^local-73] · 36 层 Prefill 门控融合验证[^local-74] · 缺失图像上传[^local-75] · 缓存验证[^local-76] · 快速预处理[^local-77]
- 单 Token Marlin Decode＋23 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传，317 个正式模型请求。九图请求实际上传 809/2772 个图像槽，少传 13.48 GiB 像素数据。语言内核额外常驻 3986.23 MiB，整卡采样峰值见上表。窗口结果[^local-78] · Marlin 与 23 层 Prefill 路由[^local-79] · 缺失图像上传[^local-80] · 缓存验证[^local-81] · 快速预处理[^local-82]
- 单 Token Marlin Decode，317 个正式模型请求。语言内核额外常驻 1801.23 MiB，整卡采样峰值见上表。窗口结果[^local-83] · Marlin Decode 路由[^local-84]
- 同期基线，319 个正式模型请求。窗口结果[^local-85]
- 图像缓存＋快速预处理，319 个正式模型请求。窗口结果[^local-86] · 缓存验证[^local-87] · 快速预处理[^local-88]
- 语言内核优化，319 个正式模型请求。Decode 权重重排额外常驻 1732.50 MiB。窗口结果[^local-89] · 144 个投影的数值验证[^local-90]

## 未验收的尝试与单项小测

- 压缩 W4、展开权重与 Decode 布局筛选（screen，仅完成单项小测）。比较原 W4 分块、展开 FP16、中心化 INT8 和两种 Decode 权重布局。报告区分冷缓存算子与整条导航路径。。[证据](../reports/navigation_w4a16_latency_kernel_screen_20261205.md)
- 长 Prefill 直接读取 K/V（screen，仅完成单项小测）。2810 和 2815 行时，与原注意力输出逐位相等的实现分别从 1.189 增至 1.214 毫秒、从 1.231 增至 1.269 毫秒。较快的 FlashAttention 实现存在浮点差异。。证据[^local-91]
- 长 Prefill 门控与下投影头对头（screen，仅完成单项小测）。在相同真实权重、输入长度及下投影计时窗口比较原 W4、cuBLASLt 与门控融合。导航表中只列实际运行过的完整配置。。证据[^local-92]
- 主机共享已预处理张量（screen，仅完成单项小测）。CPU 九图交接的中位耗时从 2.79 降至 0.27 毫秒，核对下游输入内容并验证修改检测与案例清空。此记录衡量主机交接耗时。。证据[^local-93]

## 统计口径

Marlin 在单 Token Decode 中重排 W4 权重，并使用 FP16 激活与 FP32 归约。服务启动时核对 144 个投影的全部权重值、缩放和零点。浮点运算次序可以改变少量输出值，因此另按四例原成功是否保留、逐步文本、动作及完整轨迹核验导航行为。

单步延迟为正式导航模型请求的 HTTP 往返耗时。P50、P95 和均值由每组全部正式请求重算。峰值显存取评测器窗口内约每 200 毫秒采样的整卡最大值，包含评测器预热，排除服务启动和退出前的尾请求。初筛对每种权重、每种配置各运行一个正式四例窗口，独立复测按轮次单列。

阶段时延单位为毫秒。Prefill、Decode 均含各自的输出层 Logits。语言 Prefill 含首个输出 Token 的 Logits。Decode 按实际模型前向次数统计，单次均时等于全组累计 Decode 耗时除以全组实际前向次数。未细分净差额为实测单步总时延扣除视觉、语言 Prefill 和 Decode 累计的差额。

先筛选原成功案例全部保留且请求无错误的配置。兼顾时延时，比较每种配置在 P50、P95 和均值中最小的那项降幅，优先选三项中最弱一项改善最多的方案，并列时优先使用更少峰值显存。同时给出 P50 最低的方案，并核对四例完整轨迹一致时的选择。正降幅表示耗时缩短，负降幅表示耗时增加。四个既有开发案例只用于筛选候选，原始输入、输出、动作及逐请求时延的对照均保存在配套 JSON。

[^local-1]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_marlin_visual_miss_wide_fast_awq_v2/awq/chunk01/attempt01/00_awq_w4a16_marlin_visual_miss_wide_fast/result.json`
[^local-2]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_baseline_awq_gptq_v2/awq/chunk01/attempt01/00_awq_w4a16_baseline/result.json`
[^local-3]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo0compact_visual_miss_wide_fast_gptq_v2/gptq/chunk01/attempt01/00_gptq_w4a16_combo0compact_visual_miss_wide_fast/result.json`
[^local-4]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_baseline_awq_gptq_v2/gptq/chunk01/attempt01/00_gptq_w4a16_baseline/result.json`
[^local-5]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo23_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_combo23_visual_miss_wide_fast/navigation/episode_1724/steps.jsonl`
[^local-6]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_marlin_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_marlin_visual_miss_wide_fast/result.json`
[^local-7]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_marlin_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_marlin_visual_miss_wide_fast/marlin_audit.json`
[^local-8]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_marlin_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_marlin_visual_miss_wide_fast/visual_miss_audit.json`
[^local-9]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_marlin_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_marlin_visual_miss_wide_fast/cache_audit.json`
[^local-10]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_marlin_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_marlin_visual_miss_wide_fast/fast_pixels_audit.json`
[^local-11]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_visual_miss_wide_fast/result.json`
[^local-12]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_visual_miss_wide_fast/cache_audit.json`
[^local-13]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_visual_miss_wide_fast/visual_miss_audit.json`
[^local-14]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_visual_miss_wide_fast/fast_pixels_audit.json`
[^local-15]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo12_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_combo12_visual_miss_wide_fast/result.json`
[^local-16]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo12_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_combo12_visual_miss_wide_fast/combo12_audit.json`
[^local-17]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo12_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_combo12_visual_miss_wide_fast/visual_miss_audit.json`
[^local-18]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo12_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_combo12_visual_miss_wide_fast/cache_audit.json`
[^local-19]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo12_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_combo12_visual_miss_wide_fast/fast_pixels_audit.json`
[^local-20]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo0compact_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_combo0compact_visual_miss_wide_fast/result.json`
[^local-21]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo0compact_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_combo0compact_visual_miss_wide_fast/combo0compact_audit.json`
[^local-22]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo0compact_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_combo0compact_visual_miss_wide_fast/visual_miss_audit.json`
[^local-23]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo0compact_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_combo0compact_visual_miss_wide_fast/cache_audit.json`
[^local-24]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo0compact_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_combo0compact_visual_miss_wide_fast/fast_pixels_audit.json`
[^local-25]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_cache_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_cache/result.json`
[^local-26]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_cache_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_cache/cache_audit.json`
[^local-27]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combined_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_combined/result.json`
[^local-28]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combined_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_combined/service/w4a16_kernel_install.json`
[^local-29]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combined_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_combined/cache_audit.json`
[^local-30]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_fused36_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_fused36_visual_miss_wide_fast/result.json`
[^local-31]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_fused36_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_fused36_visual_miss_wide_fast/fused36_audit.json`
[^local-32]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_fused36_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_fused36_visual_miss_wide_fast/visual_miss_audit.json`
[^local-33]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_fused36_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_fused36_visual_miss_wide_fast/cache_audit.json`
[^local-34]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_fused36_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_fused36_visual_miss_wide_fast/fast_pixels_audit.json`
[^local-35]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo23_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_combo23_visual_miss_wide_fast/result.json`
[^local-36]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo23_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_combo23_visual_miss_wide_fast/combo23_audit.json`
[^local-37]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo23_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_combo23_visual_miss_wide_fast/visual_miss_audit.json`
[^local-38]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo23_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_combo23_visual_miss_wide_fast/cache_audit.json`
[^local-39]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo23_visual_miss_wide_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_combo23_visual_miss_wide_fast/fast_pixels_audit.json`
[^local-40]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_marlin_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_marlin/result.json`
[^local-41]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_marlin_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_marlin/marlin_audit.json`
[^local-42]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_baseline_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_baseline/result.json`
[^local-43]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_cache_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_cache_fast/result.json`
[^local-44]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_cache_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_cache_fast/cache_audit.json`
[^local-45]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_cache_fast_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_cache_fast/fast_pixels_audit.json`
[^local-46]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_kernel_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_kernel/result.json`
[^local-47]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_kernel_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_kernel/service/w4a16_kernel_install.json`
[^local-48]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo23_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_combo23_visual_miss_wide_fast/navigation/episode_558/steps.jsonl`
[^local-49]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_marlin_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_marlin_visual_miss_wide_fast/result.json`
[^local-50]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_marlin_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_marlin_visual_miss_wide_fast/marlin_audit.json`
[^local-51]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_marlin_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_marlin_visual_miss_wide_fast/visual_miss_audit.json`
[^local-52]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_marlin_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_marlin_visual_miss_wide_fast/cache_audit.json`
[^local-53]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_marlin_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_marlin_visual_miss_wide_fast/fast_pixels_audit.json`
[^local-54]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_visual_miss_wide_fast/result.json`
[^local-55]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_visual_miss_wide_fast/cache_audit.json`
[^local-56]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_visual_miss_wide_fast/visual_miss_audit.json`
[^local-57]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_visual_miss_wide_fast/fast_pixels_audit.json`
[^local-58]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo12_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_combo12_visual_miss_wide_fast/result.json`
[^local-59]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo12_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_combo12_visual_miss_wide_fast/combo12_audit.json`
[^local-60]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo12_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_combo12_visual_miss_wide_fast/visual_miss_audit.json`
[^local-61]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo12_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_combo12_visual_miss_wide_fast/cache_audit.json`
[^local-62]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo12_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_combo12_visual_miss_wide_fast/fast_pixels_audit.json`
[^local-63]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo0compact_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_combo0compact_visual_miss_wide_fast/result.json`
[^local-64]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo0compact_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_combo0compact_visual_miss_wide_fast/combo0compact_audit.json`
[^local-65]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo0compact_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_combo0compact_visual_miss_wide_fast/visual_miss_audit.json`
[^local-66]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo0compact_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_combo0compact_visual_miss_wide_fast/cache_audit.json`
[^local-67]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo0compact_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_combo0compact_visual_miss_wide_fast/fast_pixels_audit.json`
[^local-68]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_cache_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_cache/result.json`
[^local-69]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_cache_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_cache/cache_audit.json`
[^local-70]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combined_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_combined/result.json`
[^local-71]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combined_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_combined/service/w4a16_kernel_install.json`
[^local-72]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combined_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_combined/cache_audit.json`
[^local-73]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_fused36_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_fused36_visual_miss_wide_fast/result.json`
[^local-74]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_fused36_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_fused36_visual_miss_wide_fast/fused36_audit.json`
[^local-75]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_fused36_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_fused36_visual_miss_wide_fast/visual_miss_audit.json`
[^local-76]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_fused36_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_fused36_visual_miss_wide_fast/cache_audit.json`
[^local-77]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_fused36_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_fused36_visual_miss_wide_fast/fast_pixels_audit.json`
[^local-78]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo23_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_combo23_visual_miss_wide_fast/result.json`
[^local-79]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo23_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_combo23_visual_miss_wide_fast/combo23_audit.json`
[^local-80]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo23_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_combo23_visual_miss_wide_fast/visual_miss_audit.json`
[^local-81]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo23_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_combo23_visual_miss_wide_fast/cache_audit.json`
[^local-82]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_combo23_visual_miss_wide_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_combo23_visual_miss_wide_fast/fast_pixels_audit.json`
[^local-83]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_marlin_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_marlin/result.json`
[^local-84]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_marlin_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_marlin/marlin_audit.json`
[^local-85]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_baseline_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_baseline/result.json`
[^local-86]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_cache_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_cache_fast/result.json`
[^local-87]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_cache_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_cache_fast/cache_audit.json`
[^local-88]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_cache_fast_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_cache_fast/fast_pixels_audit.json`
[^local-89]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_kernel_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_kernel/result.json`
[^local-90]: 本地归档 `logs/navigation_w4a16_latency_20261205/pilot4_kernel_awq_gptq_v1/gptq/chunk01/attempt01/00_gptq_w4a16_kernel/service/w4a16_kernel_install.json`
[^local-91]: 本地归档 `logs/navigation_w4a16_latency_20261205/direct_attention_micro_v2/result.json`
[^local-92]: 本地归档 `logs/navigation_w4a16_latency_20261205/gate_headtohead_v1/result.json`
[^local-93]: 本地归档 `logs/navigation_w4a16_latency_20261205/host_shared_cpu_v3/cpu_probe.json`
