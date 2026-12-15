# 单卡视觉语言导航推理优化 · Qwen3-VL 4B

在 Habitat 闭环导航中，智能体根据路线指令、当前画面和历史图像决定下一步动作。本项目在单张 **RTX 4070 Ti 12 GB** 上部署 **SimpleVLN Qwen3-VL 4B RL**，通过调整 LMDeploy 的执行与调度方式、开发 Triton 和 CUDA 低比特内核、复用历史图像特征，缩短模型的决策时间。

在[同一批 100 个开发案例](datasets/README.md)上，从初始 FP16 切换到优化后的 GPTQ W8A8，**单步延迟 P50 从 2.060 秒降至 0.653 秒（−68.31%）**，P95 降低 66.10%，整卡峰值显存降低 20.32%。导航成功率从 57% 升至 71%，路径效率加权的成功率（SPL）从 0.4720 升至 0.5800。

**保持 FP16，单步 P50 就从 2.060 秒降到 0.929 秒（−54.91%）。** 为了单独测量推理系统的贡献，项目还用相同的 FP16 权重回放了 343 条历史请求。更换执行路径和调度配置后，累计 HTTP 耗时降低 **51.25%**，每条请求的输出 Token 均一致。

[性能演进](#性能演进) · [推理系统优化](#推理系统优化) · [量化内核与视觉复用](#量化内核与视觉复用) · [方案取舍](#方案取舍) · [离线复核](#离线复核) · [代码导读](src/README.md) · [复现指南](docs/navigation_reproduction.md)

## 性能演进

一次请求最多包含 9 张图，典型九图输入约有 2,815 个 Token，而模型平均只返回约 18 个 Token。服务先编码图像，读取图文输入并预测首个 Token（Prefill），再逐个生成后续 Token（Decode）。一条回复可以给出多个动作，模拟器执行后，新的观测会改变下一次请求。[沿一次请求读源码](src/README.md#一条导航请求如何执行)

| 阶段与主要改动 | 单步延迟 P50（秒）↓ | 较上一行 |
|---|---|---:|
| [第 1 批](reports/navigation_abcd_same150_20261109.md) · 初始 FP16，按 1,024 Token 分块预填充 | 2.060 `████████████████████▋` | 起点 |
| [第 2–3 批](reports/navigation_stage2_same100_20261109.md) · FP16，统一 eager 与完整 Prefill | 2.104 `█████████████████████` | ↑ 2.11% |
| [第 4 批](reports/navigation_repair_final_20261116.md) · FP16，完整 Prefill 与 Decode CUDA Graph | 1.639 `████████████████▍` | ↓ 22.11% |
| [第 5 批](reports/navigation_precision_newsystem_same100_20261201.md) · **FP16，进程内执行与短输出调度** | **0.929** `█████████▎` | **↓ 43.31%** |
| [第 7 批原版](reports/navigation_w8a8_20261207.md) · 新系统上的 GPTQ W8A8 | 0.839 `████████▍` | ↓ 9.65% |
| [第 7 批优化版](reports/navigation_w8a8_20261207.md) · 专用内核与历史图像复用 | **0.653** `██████▌` | **↓ 22.22%** |

**为什么起点是 2.060 秒？** [第 1 批原报告](reports/navigation_abcd_same150_20261109.md)中的 2.055 秒覆盖 150 例。这里按[后续固定的 100 例](data/baseline/navigation_repair_20261112/original100.json)匹配案例号和轨迹号，从原始前两组各 50 例的 5,207 次有效请求重算中位数。各阶段降幅按未舍入的数值计算，基准随行变化，不能相加。

<details>
<summary>展开查看同 100 例的成功率、路径效率、单步延迟分位数与均值、峰值显存</summary>

| 配置 | SR ↑ | SPL ↑ | 单步延迟 P50（秒）↓ | 单步延迟 P95（秒）↓ | 平均单步延迟（秒）↓ | 峰值显存（MiB）↓ |
|---|---:|---:|---:|---:|---:|---:|
| 第 1 批 FP16（取同 100 例） | 57% | 0.4720 | 2.060 | 2.261 | 2.048 | 11653 |
| 第 2–3 批 FP16 | 66% | 0.5436 | 2.104 | 2.403 | 2.028 | 11671 |
| 第 4 批 FP16 | 66% | 0.5436 | 1.639 | 1.990 | 1.670 | 11763 |
| 第 5 批 FP16 | 66% | 0.5436 | 0.929 | 1.001 | 0.920 | 11726 |
| GPTQ W8A8 原版 | 71% | 0.5800 | 0.839 | 0.947 | 0.835 | 9155 |
| **GPTQ W8A8 优化版** | **71%** | **0.5800** | **0.653** | **0.767** | **0.657** | **9285** |

SR 为任务成功率，SPL 按路径效率加权，失败记零。每例最多 400 步，模型须在距目标小于 3 米时主动停止。首尾两组配对后，22 例由失败转为成功，8 例由成功转为失败。结果限于反复使用的开发子集，尚未覆盖完整评测集或真实机器人。

[第 3 批](reports/navigation_precision_gptq_w8a16_completed_20261128.md)沿用第 2 批的 FP16 参照。[第 6 批](reports/navigation_w4a8_same100_20261201.md)单独优化 W4A8，见[方案取舍](#方案取舍)。首尾两组的请求数从 5,207 降至 3,833，累计 HTTP 耗时从 2.962 小时降到 0.700 小时（−76.38%）。该指标受路径与请求次数共同影响，不含仿真和文件读写。中断续跑的已保存请求只计一次。

</details>

**计量口径**　单步延迟取真实导航模型请求的 HTTP 往返耗时，排除预热、收尾和仅执行队列动作的步骤。P50、P95 和均值使用每组全部有效请求，均值为请求总耗时除以有效请求次数。降幅按未舍入数据计算。峰值显存取评测窗口内约每 200 毫秒采样的整卡最大值，含桌面和缓存。跨批变化反映整套配置的表现，单项贡献另用受控实验检验。

## 推理系统优化

第一轮有一个反常结果。在[同一批 150 例](reports/navigation_abcd_same150_20261109.md)上，AWQ W4A16 的单步 P50 比 FP16 低了约 0.25 秒，但模型调用从 8,338 次增至 10,558 次，累计 HTTP 耗时从 4.709 小时增至 5.265 小时。后续实验将两个问题分开验证。固定输入测执行开销，闭环导航测整条路线的成败和代价。

### 为什么先查执行器？

固定 AWQ W4A16 权重、九图输入、18 个输出 Token 和调度间隔 16，只将 LMDeploy 的 `MPExecutor` 换成 `UniExecutor`。两边各测 10 次，语言 Prefill 均约 349 毫秒，单次 Decode 均约 8.18 毫秒，**HTTP P50 却从 1.5189 秒降到 0.9904 秒（−34.79%）**。

[分段计时](reports/navigation_latency_ipc_screen_audit_v3_20261120.md)显示，九图的像素张量占 63.28 MiB。从前端构造完提示到工作进程开始准备输入，耗时从 783.83 降到 126.01 毫秒。这个区间含等待，且可能与其他工作重叠，不能把全部差值算作数据拷贝。

项目在单卡服务中采用进程内执行，减少大张量跨进程传递。LMDeploy 0.11.1 的 HTTP 入口会重新启用多进程引擎，[适配代码](src/runtime/navigation_latency_inprocess_20261120.py#L61-L101)在构造前关闭 `enable_mp_engine`，构造后核对实际执行器及引擎状态，保存生效配置。

### 返回 18 个 Token，为什么执行了 32 次 Decode？

引擎按块调度 Decode。短回复在块中途结束时，已安排的后续前向仍可能执行。用[调度探针](src/runtime/navigation_latency_schedule_probe_20261120.py)跟踪结束信号和等待事件，再从[独立回放记录](benchmarks/summarize_navigation_latency_replay_20261120.py#L147-L182)分别统计实际前向次数和返回 Token 数。

在进程内 FP16 九图测试中，`prefill_interval` 取 1、2、4 时，固定输出 18 个 Token 的 P50 分别为 0.909、**0.880**、0.932 秒。输出延长到 64 个 Token 时，间隔 4 更快。根据导航短回复的特点，选用 **2**，保留完整 Prefill 和 Decode CUDA Graph。[查看间隔筛选](reports/navigation_latency_system_candidates_v1_audit_20261120.md#L15-L26)

### 固定权重与输入，系统改动能省多少时间？

[配对回放](reports/navigation_latency_replay_native_oldnew_v1_audit_20261120.md)按相同顺序重放 343 条历史请求，每条强制返回 18 个 Token。两组均使用 FP16，输出不送回模拟器。

| 回放指标 | 多进程，间隔 16 | 进程内，间隔 2 |
|---|---:|---:|
| 每条请求平均实际 Decode 前向次数 | 32 | **18** |
| 实际 Decode 前向总次数 | 10,976 | **6,174** |
| HTTP P50（秒）↓ | 1.868 | **0.893** |
| HTTP P95（秒）↓ | 1.905 | **0.920** |
| 平均 HTTP 耗时（秒）↓ | 1.836 | **0.895** |
| 累计 HTTP 耗时（秒）↓ | 629.793 | **307.024** |

**343 条中有 341 条更快，343 条输出 Token 全部一致。** 回放固定了输入和生成长度，测得系统改动使累计耗时降低 51.25%。回到闭环，模型自行决定何时结束。第 4、5 批 FP16 均成功 66 例，单步 P50 降低 43.31%。[系统实验与量化对照](reports/quantization_summary_20261121.md#4-系统优化后的-w4a16-结果)

## 量化内核与视觉复用

- **整套方案对比**　以第 5 批 FP16 为基线，优化后的 GPTQ W8A8 将 P50 从 0.929 秒降到 0.653 秒（**−29.72%**）。这包含量化、内核与图像复用的共同影响。
- **同权重对比**　固定 GPTQ W8A8 权重和推理系统，只改内核与图像处理，P50 从 0.839 秒降到 0.653 秒（**−22.22%**），峰值显存增加 130 MiB。

| 计算阶段 | 瓶颈与实现 | 源码 |
|---|---|---|
| 语言 Prefill | 多行输入可复用权重。启动时把权重转置到原存储空间，使每个输出通道的输入维连续，使用 Triton INT8 矩阵乘。 | [权重重排与分派](src/kernels/w8a8/linear.py#L53-L75) · [矩阵乘](src/kernels/w8a8/linear.py#L9-L31) |
| 单 Token Decode | 输入只有一行，通用分块会为无效行预留计算位置。专用内核每个程序块处理 16 个输出通道，用 DP4A 做打包整数点积，再校正零点。 | [单行点积](src/kernels/w8a8/linear.py#L34-L51) · [共享 PTX 指令](src/kernels/w4a8/decode_dp4a.py#L22-L24) |
| 历史图像 | 相邻请求会重复读取历史画面。在同一案例内复用 JPEG 解码、预处理和视觉特征，只上传并编码缺失图像，按原顺序组装。 | [预处理缓存](src/vision/navigation_w4a8_jpeg_preprocess_next_20261204.py) · [视觉特征复用](src/vision/navigation_w4a16_visual_miss_20261205.py) |

[四例筛选](reports/navigation_w8a8_20261207.md#四例筛选)中，原版 P50 为 0.842 秒，只复用图像降到 0.772 秒，只改内核降到 0.732 秒，两者组合为 **0.662 秒**。扩大分块后回升到 0.714 秒，因此保留前一配置。以下结果覆盖筛选用的 4 例和其余 96 例。

![同权重 GPTQ W8A8 单步平均耗时从 835.05 降至 657.06 毫秒。](docs/assets/w8a8-latency.svg)

**平均每次请求节省约 178 毫秒**，其中语言 Prefill 节省 98.41 毫秒，视觉编码节省 72.41 毫秒，Decode 累计节省 9.16 毫秒。图中为均值，Prefill、Decode 均含各自的输出层 Logits。[分阶段计时与未细分差额](RELEASE_NOTES.md#单步时间省在哪里)

[百例验证](reports/navigation_w8a8_20261207.md#百例结果)中，优化前后各有 3,833 次有效请求，**100 例的逐步输出、动作与完整语义轨迹均一致**。两版都保留全部视觉 Token。单看未参与筛选的 96 例，P50 降低 22.27%。

## 方案取舍

在[第 7 批的 10 种量化配置](reports/README.md)中，以新系统 FP16 的 66 次成功为门槛，GPTQ W8A8 和 AWQ W8A8 的 P50 最低，分别为 0.653 秒和 0.656 秒，成功 71 例和 70 例。两者只差约 3 毫秒。其他方案展示了速度、显存和导航质量之间的取舍。

| 技术路线 | 实现与实验观察 |
|---|---|
| [W4A8 布局与融合](reports/navigation_w4a8_winner100_20261205.md) | [第 6 批](reports/navigation_w4a8_same100_20261201.md)对 AWQ 采用[权重预展开](src/kernels/w4a8/prefill.py#L34-L49)将 P50 从 0.856 降到 0.667 秒，额外常驻缓存约 3,465 MiB。再加入[专用 Decode](src/kernels/w4a8/group_major_decode.py)、[SiLU 与量化融合](src/kernels/w4a8/silu_fusion.py#L11-L32)和图像复用，降到 0.515 秒，三版均成功 65 例。 |
| [W4A4 原生 INT4](reports/navigation_w4a4_selected_same100_20261206.md) | 初版出现[输出截断和格式错误](reports/navigation_precision_gptq_w8a16_completed_20261128.md)。[修复后](reports/navigation_repair_final_20261116.md)继续优化 [CUDA MMA](src/kernels/w4a4/int4_mma.cu#L17-L75) 与[打包 Decode](src/kernels/w4a4/packed_decode.py)。GPTQ 版 P50 最低，达到 0.498 秒，但只成功 58 例。 |
| [W4A16](reports/navigation_w4a16_selected_same100_20261206.md) | GPTQ 版适配 [Marlin 单 Token Decode](src/kernels/w4a16/marlin_adapter.py)，调整门控输出布局并复用视觉特征，P50 从 0.788 降到 0.666 秒，成功数从 68 增至 69。 |
| [W8A16](reports/navigation_w8a16_20261207.md) | GPTQ 版改用 cuBLAS Prefill、[专用 Decode](src/kernels/w8a16/dequant_gemm.py) 和图像复用后，P50 从 1.033 降到 0.776 秒。两版均成功 66 例，其中 1 例由失败转为成功，另 1 例由成功转为失败。 |
| [视觉 Token 压缩](reports/navigation_fp16_dart75_same100_20261207.md) | FP16 + DART 每张图保留 225/300 个视觉 Token。优化[筛选](src/vision/navigation_fp16_dart75_selector_20261207.py)和图像处理后，P50 从 0.853 降到 0.763 秒（−10.59%），两版均成功 72 例。 |

### 为什么 W8A8 保留全部视觉 Token？

复用已经编码的特征可以减少重复计算，裁剪视觉 Token 则会改变语言模型看到的信息。叠加优化后，需要把模型输出送回模拟器重新走完整条路线。

- 在[独立统计的 150 例组合实验](reports/navigation_combo150_summary_20261126.md#导航质量及闭环请求时延)中，GPTQ W4A16 加入 DART 75% 后，P50 从 0.793 降到 0.709 秒，成功数从 102 降到 92。
- 在后续的固定百例验证中，GPTQ W8A8 加入 DART 75% 后，P50 从 0.653 降到 0.588 秒，成功数从 71 降到 58。改为保留当前画面的全部 Token、仅在满九图时用 SparseVLM 压缩历史画面，P50 为 0.629 秒，成功 68 例。与无压缩版相比，请求次数从 3,833 增至 4,186，累计 HTTP 耗时增加 4.03%。

因此，兼顾导航成功率与决策速度时，优先选择保留完整视觉 Token 的 GPTQ W8A8。两项 W8A8 组合结果来自 2026 年 12 月 12–13 日的本地百例报告，使用第 7 批无压缩对照，跨日计时会有波动，组合明细尚未随仓库发布。

## 离线复核

克隆仓库后可用 Python 3.10+ 标准库复核，无需 GPU、模型权重或场景文件。

```bash
git clone https://github.com/guzhenqian/project2-vln-inference.git
cd project2-vln-inference
python -B checks/verify_w8a8_release.py
```

[复核脚本](checks/verify_w8a8_release.py)从 [15,106 次有效请求](reports/w8a8_latency_samples_20261212.json)复算 AWQ 和 GPTQ W8A8 各自优化前后的百例指标。看到 `PASS: four published 100-case results and latency reductions verified.` 表示四组汇总一致。

<details>
<summary>用公开的 343 对 FP16 回放记录复算系统收益</summary>

在仓库根目录启动 Python，运行以下代码。先核对每对输入和输出 Token 的哈希，再统计实际 Decode 次数与累计 HTTP 秒数。

```python
import json
from pathlib import Path

path = Path("reports/navigation_latency_replay_native_oldnew_v1_audit_20261120.json")
runs = json.loads(path.read_text(encoding="utf-8"))["sessions"]
fp16 = {r["label"]: r["measurements"] for r in runs if r["group"] == "fp16"}
old, new = fp16["fp16_mp16"], fp16["fp16_inprocess2"]
assert len(old) == len(new) == 343
for a, b in zip(old, new):
    assert a["semantic_payload_sha256"] == b["semantic_payload_sha256"]
    assert a["output_tokens_sha256"] == b["output_tokens_sha256"]

def total(rows):
    return sum(r["http_total_s"] for r in rows)

for rows in (old, new):
    print(sum(r["actual_decode_forwards"] for r in rows), round(total(rows), 3))
print(f"HTTP reduction: {1 - total(new) / total(old):.2%}")
```

两行结果应为 `10976 629.793` 和 `6174 307.024`，累计耗时降低 `51.25%`。[回放数据](reports/navigation_latency_replay_native_oldnew_v1_audit_20261120.json) · [回放程序](benchmarks/run_navigation_latency_replay_20261120.py)

</details>

**复核范围**　[第一批逐例记录](reports/navigation_abcd_same150_20261109.json)和[固定百例名单](data/baseline/navigation_repair_20261112/original100.json)可核对初始 SR 与 SPL。重算该子集的延迟、峰值显存及 68.31% 的整体降幅还需要本地原始请求与显存采样。W8A8 逐步输出、动作和轨迹比对也需要原始日志。

## 仓库与复现

| 阅读目的 | 入口 |
|---|---|
| 理解模型和优化过程 | [项目导读](docs/README.md) · [瓶颈与原理](docs/navigation_optimization.md) · [发布记录](https://github.com/guzhenqian/project2-vln-inference/releases/tag/vln-benchmarks-2026-12-12) |
| 查看关键实现 | [推理运行时](src/runtime/) · [权重量化](src/quantization/) · [GPU 内核](src/kernels/) · [视觉处理](src/vision/) · [闭环评测](src/evaluation/) |
| 追溯实验和结果 | [性能基准](benchmarks/) · [实验编排](experiments/) · [逐例数据](reports/navigation_same100_cases_20261208.csv) · [分批报告](reports/README.md) |
| 准备环境与运行检查 | [环境与协议](setup/) · [模型配置](configs/) · [固定案例](datasets/) · [启动脚本](scripts/) · [单元测试](tests/) · [检查工具](checks/) |
| 查看早期 2B 演示 | [图片问答与视频演示](docs/demo_2b.md) · [FastAPI 与 Gradio 源码](demo/README.md) |

运行历史服务或 GPU 实验前，请按[复现指南](docs/navigation_reproduction.md#准备历史运行目录)准备独立目录，恢复冻结实验所需的原始文件名和相对路径。离线复核可直接在仓库根目录执行。
