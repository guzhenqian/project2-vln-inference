# 单卡视觉语言导航推理优化

在 RTX 4070 Ti 12 GB 上部署 SimpleVLN Qwen3-VL 4B RL，用 Habitat 做闭环导航评测。**每次请求平均只生成约 18 个 Token，如何在保留导航质量的同时缩短单步延迟？**

**[优化过程与关键代码](docs/navigation_optimization.md)** · **[发布说明与测试报告](RELEASE_NOTES.md)** · [复现实验](docs/navigation_reproduction.md) · [逐案例数据](reports/navigation_same100_cases_20261208.csv)

先减少进程间传递和多余的 Decode 前向，再按量化格式分别优化矩阵计算与权重布局，并复用导航历史中的重复图像。在同一批 100 个开发案例中，GPTQ W8A8 的单步延迟 P50 从 0.839 秒降至 **0.653 秒**，成功数保持 **71/100**。这 22.22% 的降幅来自同一系统下的内核和图像复用，两版均未使用 Token 压缩。

在仓库根目录运行 `python -B checks/verify_w8a8_release.py`，可用 Python 3.10+ 标准库从 [15,106 次有效请求](reports/w8a8_latency_samples_20261212.json)复算 AWQ、GPTQ 两种 W8A8 优化前后的结果，无需 GPU。

早期部署使用 Qwen3-VL-2B-Instruct 验证 LMDeploy、FastAPI、Gradio 图片问答与视频功能。下文的导航评测使用 4B 模型。

## 项目进展 · 2026 年 12 月 8 日

在 RTX 4070 Ti 12 GB 上，五种量化格式和 FP16＋DART 75% 都完成了同一批 100 个导航开发案例的验证。每一行对应 100 例，失败案例计入 SR 和 SPL。下表列出各专项最终入选版本，FP16 和 DART 原版供对照。

| 配置 | SR ↑ | SPL ↑ | 单步延迟 P50（秒）↓ | 单步延迟 P95（秒）↓ | 峰值显存（MiB）↓ |
|---|---:|---:|---:|---:|---:|
| FP16 基线 | 66% | 0.5436 | 0.929 | 1.001 | 11726 |
| AWQ W4A16 优化版 | 63% | 0.5365 | 0.671 | 0.821 | 10189 |
| GPTQ W4A16 优化版 | 69% | 0.5819 | 0.666 | 0.833 | 10127 |
| AWQ W4A8 优化版 | 65% | 0.5599 | 0.515 | 0.617 | 11280 |
| GPTQ W4A8 优化版 | 63% | 0.5487 | 0.513 | 0.624 | 11472 |
| AWQ W4A4 优化版 | 53% | 0.4472 | 0.506 | 0.647 | 9768 |
| GPTQ W4A4 优化版 | 58% | 0.4935 | 0.498 | 0.641 | 9559 |
| AWQ W8A16 优化版 | 65% | 0.5445 | 0.778 | 0.889 | 10108 |
| GPTQ W8A16 优化版 | 66% | 0.5437 | 0.776 | 0.889 | 10186 |
| AWQ W8A8 优化版 | 70% | 0.5796 | 0.656 | 0.772 | 9392 |
| GPTQ W8A8 优化版 | 71% | 0.5800 | 0.653 | 0.767 | 9285 |
| FP16＋DART 75% 原版 | 72% | 0.5982 | 0.853 | 0.964 | 11858 |
| FP16＋DART 75% 优化版 | 72% | 0.5982 | 0.763 | 0.877 | 11810 |

单步延迟取所有有效导航模型请求的 HTTP 往返时间，合并请求后计算分位数。峰值显存为评测窗口内的整卡采样峰值。保留 75% 指每张图保留 225/300 个视觉 Token。各专项在不同窗口运行，优化收益以该专项同格式、同权重的原版为基准。各轮基线及可下载数据见[新系统九组百例对照](reports/navigation_precision_newsystem_same100_20261201.md)、[机器可读汇总](reports/project_progress_20261208.json)和[逐案例 CSV](reports/navigation_same100_cases_20261208.csv)。

- **FP16＋DART 75%。** 四例筛出的图像复用＋GPU 选择器（4 个视觉枢轴、4 个共享文本枢轴）使百例 P50 降低 10.59%，P95 降低 9.08%。两版的 3,960 次模型输出、100 条动作序列和导航轨迹逐一相同。单看未参与筛选的 96 例，P50 仍降低 10.46%。[四例筛选](reports/navigation_fp16_dart75_opt_20261207.md) · [百例验证](reports/navigation_fp16_dart75_same100_20261207.md)
- **W4A8。** 启动时精确展开并重排 W4 权重，建立约 3465 MiB 的额外常驻 INT8 执行缓存，调优 Prefill 分块。再优化单 Token Decode、融合 SiLU 与 A8 量化，并复用图像特征、解码及预处理。AWQ 的 P50 逐轮为 0.856 → 0.667 → 0.515 秒，GPTQ 为 0.861 → 0.658 → 0.513 秒。两组各轮成功数分别为 65 和 63。[Prefill 内核百例](reports/navigation_w4a8_same100_20261201.md) · [后续四项优化百例](reports/navigation_w4a8_winner100_20261205.md)
- **W4A16 与 W4A4。** W4A16 的 AWQ、GPTQ 单步延迟 P50 分别降低 15.05%、15.37%，成功数分别由 66 变为 63、由 68 变为 69。W4A4 的 P50 分别降低 49.38%、50.15%，成功数仍为 53、58，峰值显存分别增加 2365、2195 MiB。[W4A16 百例](reports/navigation_w4a16_selected_same100_20261206.md) · [W4A4 百例](reports/navigation_w4a4_selected_same100_20261206.md)
- **W8A16 与 W8A8。** W8A16 的 AWQ、GPTQ 单步延迟 P50 分别降低 24.77%、24.84%，总成功数持平，逐例各有 3 对和 1 对成功、失败互换。W8A8 单独实跑原版与入选版，P50 分别降低 21.81%、22.22%，两种权重各自的百例输出和轨迹完全一致。[W8A16 百例](reports/navigation_w8a16_20261207.md) · [W8A8 百例](reports/navigation_w8a8_20261207.md)

另有量化与 Token 压缩的组合实验。AWQ/GPTQ W4A16 分别搭配 DART 75% 和 SparseVLM 75%，四种组合及三个参照各完成同一批 150 例。例如 GPTQ W4A16＋SparseVLM 75% 成功 98/150 例，单步延迟 P50 为 0.6973 秒。[七组同 150 例报告](reports/navigation_combo150_summary_20261126.md) · [实验代码与复现说明](docs/navigation_reproduction.md#2026-年-12-月百例专项)

## 历史阶段 · 2026 年 11 月 21 日量化时延研究

完整结果见[量化实验总结与分析](reports/quantization_summary_20261121.md)，可下载[老师版 Word 报告](reports/量化实验结果总结与分析_20261121.docx)。本轮量化时延研究已收尾。

FP16 与 AWQ/GPTQ 各四种规格（W4A16、W4A8、W4A4、W8A16）均完成同批 100 条导航评测，共 900 次案例评估，九组均零运行、格式和截断错误。W4A16 综合表现最好；W4A4 仍有质量损失，W8A16 在当前实现下没有端到端时延优势。此前“部分规格未完成”的状态已被[最终九组结果](reports/navigation_repair_final_20261116.md)取代。

后续系统优化对 FP16 和两种 W4A16 使用相同配置。在 RTX 4070 Ti 12GB、batch＝1、九图 2815 输入 token、固定 18 输出 token 条件下，各测 10 次取中位数：

| 指标 | FP16 | AWQ W4A16 | GPTQ W4A16 |
| --- | ---: | ---: | ---: |
| 语言 Prefill /ms | 322.12 | 348.79 | 349.05 |
| Decode /ms 每次实际前向 | 17.85 | 8.18 | 8.20 |
| 完整 HTTP 请求 /s | 0.880 | 0.739 | 0.740 |
| Decode 耗时降幅 | 基线 | 54.2% | 54.1% |
| 完整请求耗时降幅 | 基线 | 16.1% | 15.9% |

实际导航平均输入约 2770 token、输出约 18 token。相同九图输入仅将固定输出从 18 增至 64 token，AWQ 请求耗时降幅由 16.1% 增至 31.6%，支持“长输入、短输出限制量化端到端收益”的判断。视觉编码仍约 138 ms，当前 W4A16 prefill 未获加速；阶段 GPU 计时与 HTTP 边界不同，不直接相加中位数。

343 条匹配回放中，两种 W4A16 相对 FP16 的请求 P50 降幅均约 16.3%。AWQ 系统优化前后 P50 降低 52.8%，FP16 同样降低 52.2%；这不是量化本身获得 50% 以上端到端收益。三种模型另完成各 20 条导航验证，同权重新旧路径动作、文本和完整轨迹一致。历史同 100 条 W4A16 整卡采样峰值降低约 43%—45%；该显存口径和旧轮时延不与新版混算。

- [固定输入审计](reports/navigation_latency_system_confirmation_reverse_v1_audit_20261120.md)与[统计摘要](reports/navigation_latency_system_confirmation_summary_20261120.json)
- [343 条匹配回放审计](reports/navigation_latency_replay_native_oldnew_v1_audit_20261120.md)与[结果摘要](reports/navigation_latency_replay_summary_20261120.json)
- [最终结论与限制](reports/navigation_latency_conclusion_20261121.json)、[原配置及结果凭据归档](setup/reproduction/latency_20261120/archive_manifest.json)
- [新增入口及复现边界](docs/navigation_reproduction.md#2026年11月量化时延研究归档)

新增 INT8 prefill、视觉缓存和其他 W4 内核候选按各自记录保留失败、未执行或用户停止的状态，不能计为已落地收益。源码、参数、摘要和审计随仓库发布；模型、授权场景、图像张量和完整原始日志按既有约定保留本地。

## 历史阶段结果

**2026-11-12 阶段记录：** 当时采用按输入行数分别调优与 decode CUDA Graph，保留原量化权重。九图短输出单例优化前后收益及当时尚未完成的质量状态见[优化前后对比](reports/navigation_w4a16_optimization_20261112.md)、[方法与失败记录](reports/navigation_w4a16_optimization_method_20261112.md)。这些历史条件不同于上方统一配置后的最终比较；[原精度结果](reports/navigation_precision_progress_20261110.md)保留原样供追溯。

**已完成的第二阶段算法比较：九组50条初筛及累计100条复筛。** 七个新配置完成真实接入验收和同100条导航，DART75/50复用相同子集；900条逐配置案例记录及新运行29,227对执行记录独立复核通过，九组均无请求/解析错误。统一采用eager、3072完整prefill与原统计方式。DART75成功72/100；SparseVLM-v1单层无合并75%成功69/100，P95低8.26%；AWQ/GPTQ成功66/68条，整卡峰值6863/7160MiB。当前保留这两种量化与两个75%配置作为组合候选，差异仍属单次开发子集观察，新组合尚未启动。见[最新进展与九组100条结果](reports/project_progress_20261110.md)、[完整对比](reports/navigation_stage2_same100_20261109.md)、[算法适配问题台账](reports/navigation_algorithm_adaptation_log.md)。

第一阶段A/B/C/D已完成同一冻结清单的150条导航任务，另完成DART50%消融；下表保留第一阶段结果，其执行环境差异见表后说明。第二阶段原始基线/AWQ重新运行，不能用下表旧A/B直接代替本轮对照。[第一阶段进展](reports/project_progress_20261109.md)。

**2026-11-10 历史量化速度排查：** 当时固定同两/九图和64输出token的分段实测中，eager W4A16路径虽然降低显存，但长prefill更慢、decode未体现加速；原闭环请求差异不能替代固定工作量对比。见[固定输入分段计时与瓶颈](reports/navigation_quant_timing_20261110.md)。该结论只对应当时实现，后续修复和系统优化结果见上方最终汇总。

| 同一批 150 条 | A：FP16 | B：AWQ | C：DART 75% | D：AWQ＋DART 75% |
| --- | ---: | ---: | ---: | ---: |
| 成功数 | 81 | 60 | 104 | 90 |
| 成功率 SR | 54.00% | 40.00% | **69.33%** | 60.00% |
| 路径效率 SPL | 0.4535 | 0.3216 | **0.5814** | 0.4996 |
| 真实请求中位延迟 /秒 | 2.055 | 1.803 | 1.972 | 1.840 |
| 整卡采样峰值 /MiB | 11655 | 8351 | 11775 | **7537** |

C 的导航质量在本批结果中最好；D 的整卡采样峰值最低，成功率比单独 AWQ 高 20 个百分点，但比 C 低 9.33 个百分点。DART 保留 50% 得到 86/150 成功、SR57.33%、SPL0.4834：相对 75% 单次请求中位延迟低 5.53%，但成功率低 12 个百分点、累计真实请求耗时高 14.01%，因此当前优先保留 75%。本轮未测试 AWQ＋DART 50%。

[四组完整对比](reports/navigation_abcd_same150_20261109.md) · [逐案例结果与源报告哈希](reports/navigation_abcd_same150_20261109.json) · [600 条记录独立复核](reports/navigation_abcd_delivery_audit_20261109.json) · [75%/50%消融](reports/navigation_dart75_vs50_same150_20261109.md)

统计仅覆盖固定 150 条开发子集、每档一次运行，不是官方全量 1839 条结果。A/B 使用 CUDA graph 和 1024 分块 prefill，C/D 使用 eager 和 3072 完整 prefill；D 另有 AWQ 执行记录开销，延迟差异不能直接称为纯算法加速。请求统计排除预热与动作队列零秒；显存是约 200ms 间隔的整卡采样，包含桌面及缓存，DART 未减少固定 KV 池的分配。

10/30—10/31 的小样本学习阶段已完成 SFT/RL 对照、首轮 AWQ 校准及 FP16 匹配对照。原 6 条教学任务中 RL 成功 3/6，另 6 条任务成功 4/6；首轮 AWQ 分别为 2/6、2/6。这些历史任务集与上表 A/B/C/D 组含义不同，不混合计算。原 2B 业务功能与历史实验记录保留；以下部署命令属于早期 2B 业务验证路径，不能用于直接复现上述 4B 导航压缩结果。

## 导航评测回放（本地）

保留两个独立页面：原Gradio UI用于视频送帧和新推理；导航回放页读取Habitat实际保存的画面、模型回答和评测结果，不调用模型。这样可以复盘真实动作及成败，不把重新推理的结果当成原评测记录。

在项目根目录的WSL终端执行（Windows PowerShell可用同名`.ps1`脚本）：

```bash
bash scripts/start_navigation_replay.sh logs/learning_baseline6_20261031_153519
```

打开 http://127.0.0.1:8766/ 。若已有回放服务，直接刷新网页即可。以后传入新的运行目录即可复用；无需启动模型服务或重跑评测。页面支持逐步播放、最终画面、成败筛选、ID搜索、每页12条任务，以及首次进入3米、首次碰撞和下次模型调用跳转。正在运行时每2秒同步；完成后停止自动同步。

画面对应动作执行前，距离和碰撞对应执行后；最终画面单独显示。模型只输出动作时，页面不会补造理由。任务结果解释来自STOP、距离和步数等记录，不代表模型的内部思考。上述路径对应历史6条教学任务；查看新的150条运行时传入其某一批次目录（如`logs/<run>/batch_01`）。原始图像与日志在本地保留，不随仓库分发。

历史6条教学任务为3条成功、SR50%、SPL0.4357；751个动作步中只有204次真实模型请求，请求中位2.224秒。原始summary将547个队列动作的0秒值混入请求统计，不能直接作为模型延迟使用；本次四组报告已统一按真实请求计时。

10月24日的单帧/视频工程验证见[原baseline报告](reports/baseline_report_20261024.md)。视频文件FPS不能用作模型决策频率，提示词对照的耗时变化不能用作推理加速成果。

## 业务功能与已完成工作

业务层提供图片问答与视觉语言导航接口：接收图像和自然语言指令，管理导航任务，调用模型并解析场景描述、动作和航点；Gradio页面支持本地视频送帧与结果展示。业务代码位于 `Qwen3VL-main/Qwen3VL-main/`，许可证见 [LICENSE](Qwen3VL-main/Qwen3VL-main/LICENSE)。

本项目已完成：

- WSL2 Ubuntu与独立Python环境配置、GPU计算验证。
- 固定版本2B模型下载、权重完整性校验及单卡运行。
- 模型直连与FastAPI业务层图片问答验证。
- 导航任务创建、同步单帧处理、离线视频送帧和页面展示。
- 修复页面在任务结束后继续送帧导致重复400报错的问题。
- 补充原始模型输出、终止原因、解析结果和速度的诊断日志。
- 修复WSL下中文叠加字体路径。
- 修复异步帧编号重复，并以真实请求复核结果关联。
- 固定5张输入完成初步串行计时，补充约200毫秒间隔的整卡显存采样。
- 增加可切换的`baseline_v1`/`grounded_stop_v2`系统提示词，并记录实际版本与哈希；同一组图片分别完成50次真实请求。
- 修复无效JSON/纯文本解析时默认前进、否定到达与字符串布尔误判，以及异步首帧尚无结果时默认前进的问题；26种异常用例和100条历史回答离线回放通过。
- 增加使用单调时钟的准备、模型调用、解析分段计时；已采集5条正式分段样本，核对各段与业务总耗时一致。
- 固定12张图像及探索任务，完成首轮12次和6次复测，保留原始回答、解析结果、来源及哈希；完成逐图初审并保留待定项。
- 完成 Habitat 导航闭环、原作者动作策略接入、固定150条成员与轨迹校验，以及独立导航回放。
- 完成语言层 AWQ W4A16 权重量化、DART 75%/50%视觉token裁剪，以及 AWQ＋DART 75%组合实验。
- 通过真实执行记录核对量化算子、保留token数、DeepStack、位置编码和分层KV一致性，完成同150条结果与请求计时复核。

## 历史2B业务baseline结果（2026-10-24）

| 维度 | 结果与范围 |
| --- | --- |
| 质量诊断 | 12张图来自2个TUM序列，首轮+复测共18次；18/18处理成功且JSON有效，不代表导航质量通过 |
| 明确失败 | 两张桌面图在探索任务下各3/3给出非零前进；缺少地面证据的问题已存在于模型原始回答中 |
| 固定输入性能 | 10/19 v2提示词50次正式请求，客户端中位1.348秒；与原版的耗时差不能宣称推理加速 |
| 分段线索 | 10/20的5条正式样本中，模型调用中位1.246063秒，占累计业务耗时约99.977%；包括后端HTTP及调度，不是纯GPU耗时 |
| 整卡显存 | 独立采样窗口最大7710 MiB，约7.53 GiB；不是模型专属显存或精确瞬时峰值 |
| 视频功能 | 历史已验证送帧、显示、中文叠加及结束处理；本轮确认加载首帧，未新增完整连续运行或新模型结果频率测量 |

公开的[逐条结果摘要](reports/baseline_results_20261024.json)包含18条原始回答、解析与耗时、图像哈希和分项审核说明，未包含原始服务日志、机器绝对路径或图片。图片审阅包单独提供；该诊断集不是官方导航标注或独立场景泛化测试。

## 初步实测（2026-10-19）

1次预热后，5张固定640×480图片各提交1次独立同步导航请求：客户端等待中位数 **1.611秒**（1.494–1.848秒），业务处理中位数 **1.604秒**。另一次相同请求流程中，整卡显存采样最大值 **7710 MiB**；包含预热、辅助开销、桌面和其他GPU进程，可能遗漏短时峰值。

这不是纯GPU耗时、稳定P95、视频决策频率或导航质量通过结论。范围、方法、复现命令和限制见[初步性能记录](项目2_初步性能记录.md)。

进一步对5张图各重复10次，两轮均另加1次预热；每轮51条请求各匹配一条真实业务诊断，无丢帧或流水线错误：

| 项目 | 原版提示词，50次 | grounded_stop_v2，50次 |
| --- | ---: | ---: |
| 客户端完整请求等待中位数 | 1.470秒 | 1.348秒 |
| 客户端等待范围 | 1.300～2.717秒 | 1.015～1.927秒 |
| 原始JSON含非零航点 | 2次 | 0次 |
| 原始JSON自报已到达 | 9次 | 0次 |
| 正常结束且JSON有效 | 50次 | 50次 |

本轮仅反映桌面样例中停止约束的改善；新版至少5条理由仍声称可在桌面移动，整体质量未通过。输入与生成长度均变化，耗时下降不构成推理引擎加速结论。完整证据见[提示词对照报告](reports/navigation_prompt_v2_comparison_20261019.md)。

原业务目录中的README、部署文档仍保留原方案（例如32B、多卡及响应频率描述）。这些描述不是本项目已经实测的成果；当前配置与验证范围以本页及[baseline报告](reports/baseline_report_20261024.md)为准。[10/19阶段汇报](项目2_阶段汇报_20261019.md)保留当时状态。

## 架构

```text
浏览器
  └─ Gradio 页面 :7860（独立页面环境）
       └─ FastAPI 业务服务 :20000（任务、帧采样、提示词与结果解析）
            └─ LMDeploy :23333（GPU模型推理）
```

FastAPI启动日志中的“模型加载完成”对应HTTP客户端初始化；模型权重由LMDeploy进程加载。异步帧接口可能返回历史结果或首帧默认值，接口响应次数不等于模型产生新结果的次数。

## 早期2B业务验证环境

| 项目 | 配置 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4070 Ti，12282 MiB |
| 系统 | Windows + WSL2 Ubuntu |
| Python | 3.12.14 |
| 推理环境 | PyTorch 2.5.1+cu121、Torchvision 0.20.1+cu121、Triton 3.1.0 |
| 模型框架 | LMDeploy 0.11.1、Transformers 4.57.6 |
| 页面环境 | Gradio 5.49.1，与推理环境分离 |
| 运行配置 | 单卡、BF16、session_len=2048、max_batch_size=1 |

## 从源码运行2B业务服务

以下命令在WSL Ubuntu中、仓库根目录下执行。前提是GPU驱动和WSL GPU访问可用，并已安装 `uv`。

### 1. 创建推理与页面环境

```bash
uv venv --python 3.12.14 ~/.venvs/project2
uv pip install --python ~/.venvs/project2/bin/python torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install --python ~/.venvs/project2/bin/python -r setup/inference-requirements.txt -e ./Qwen3VL-main/Qwen3VL-main

uv venv --python ~/.venvs/project2/bin/python ~/.venvs/project2-webui
uv pip install --python ~/.venvs/project2-webui/bin/python -r setup/webui-requirements.txt
```

### 2. 下载固定版本模型并检查

```bash
source ~/.venvs/project2/bin/activate
hf download Qwen/Qwen3-VL-2B-Instruct --revision 89644892e4d85e24eaac8bacfd4f463576704203 --local-dir models/Qwen3-VL-2B-Instruct
python checks/check_gpu.py
python checks/check_inference_imports.py
python checks/check_model_files.py
python checks/check_business_imports.py
```

模型文件与校验信息见 `setup/model-manifest.json`。权重不随仓库上传。

### 3. 启动三个服务

在三个终端分别进入仓库根目录并运行一条命令，启动后保留终端：

```bash
bash scripts/start_lmdeploy_2b.sh
```

```bash
PROJECT2_NAV_PROMPT_PROFILE=grounded_stop_v2 bash scripts/start_business_api.sh
```

```bash
bash scripts/start_webui.sh
```

在Windows浏览器打开 http://localhost:7860 ，页面应显示服务正常、模型为Qwen3-VL-2B-Instruct。

上面显式选择本次已测的新版提示词；不指定`PROJECT2_NAV_PROMPT_PROFILE`时，启动脚本默认使用保留的`baseline_v1`。不要把两个版本的测量混在一起。

### 4. 准备公开样例并检查业务

```bash
~/.venvs/project2/bin/python checks/prepare_tum_sample.py
~/.venvs/project2-webui/bin/python checks/prepare_tum_video.py
~/.venvs/project2/bin/python checks/check_image_api.py --base-url http://127.0.0.1:20000
~/.venvs/project2/bin/python checks/check_navigation_api.py
```

样例来自[TUM RGB-D官方数据](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download)。视频准备脚本读取数百MB压缩流，选取最早150张RGB帧，按时间排序后编码MJPG AVI，记录来源、时间戳及哈希；不保存完整数据集压缩包。

页面“视频路径或URL”应填写WSL可读的绝对路径，例如仓库所在目录下的 `/mnt/e/.../data/tum_rgbd/desk_clip_150.avi`。点击“加载视频”，输入指令、发布任务，再点击“开始”；测试完点击“停止”。

当前样例指令：

```text
观察当前桌面场景，寻找键盘。如果画面不能确认机器人可通行的地面路径，请保持停止并说明原因。
```

## 检查与证据

- `checks/`：GPU、模型文件、接口、页面、中文字体与相关修复的检查脚本。
- `scripts/`：本项目三个服务的单卡启动脚本。
- `setup/`：依赖文件、模型清单及修改前的部分原文件备份。
- `项目2_阶段汇报_20261019.md`：阶段结果与尚未解决的问题。
- `项目2_初步性能记录.md`：初步请求耗时、显存采样方法及结果。
- `reports/initial_measurements_20261019.json`：可分享的实测摘要、5条原始模型回答及本地原始记录哈希，已去除机器绝对路径。
- [原版50次记录](reports/repeated_measurements_20261019.json)、[新版50次记录](reports/grounded_stop_v2_measurements_20261019.json)：保留逐次原始回答、计时与诊断关联，去除机器绝对路径。
- [无有效结果默认停止修复](reports/fallback_stop_fix_20261019.md)：修改范围、26种异常用例与100条历史回答回放证据。
- [10/24 baseline报告](reports/baseline_report_20261024.md)、[公开结果摘要](reports/baseline_results_20261024.json)：质量诊断、已有性能、分段线索与视频证据范围。
- `logs/`：在本地生成的真实请求、响应和诊断记录；不上传仓库。

业务启动脚本当前设置 `PROJECT2_DIAGNOSTICS=1`，诊断条目以 `VLN_DIAGNOSTIC` 标识。诊断开销需在后续性能测量中明确记录。部分检查使用模拟响应，并明确打印mocked；这类检查只验证代码行为，不能视为真实模型实验。

以下离线回归不连接模型服务：

```bash
~/.venvs/project2/bin/python checks/check_prompt_profiles.py
~/.venvs/project2/bin/python checks/check_fallback_stop.py
~/.venvs/project2/bin/python checks/check_navigation_diagnostics.py
```

真实重复测量应在页面停止播放、没有其他请求且服务已使用对应提示词版本时运行，例如：

```bash
~/.venvs/project2/bin/python checks/prepare_baseline_inputs.py
~/.venvs/project2/bin/python checks/measure_initial_latency.py --repeats 10 --prompt-profile grounded_stop_v2
```

脚本用预热诊断核对实际版本，新版记录使用独立文件名；不会将格式有效或零速度自动视为导航质量通过。当天两轮真实对照发生在默认停止修复之前；之后回放100条有效JSON结果不变，不能把离线回放视为新的模型测量。

12图诊断脚本及离线性能汇总的用法、所需本地数据见[复现说明](reports/baseline_report_20261024.md#复现与验证)。这些脚本不会自动获取整套评测数据；图片和完整运行日志保存在本地，公开JSON可直接审阅已有结果。

## 早期2B业务的已知限制

1. 部分模型文字理由与航点及任务约束不一致，正式质量验收未完成。
2. 原版50次重复测量复现2次非零航点和9次模型自报到达，均存在于原始JSON；新版同任务50次未再出现，但10/24探索任务下桌面错误前进仍复现。已补充可见地面的移动候选，尚无独立场景泛化或真实到达验证。
3. 异步请求编号重复已修复，排队、采样跳过、丢帧及超时检查通过；服务已重启，首轮6次真实请求（含预热）各匹配一条诊断记录。编号可以有空缺，不能将最大编号当作处理数量。
4. TUM样例用于部署联调和轻量诊断，没有本项目正式语言导航成功标签；12图只有2个来源序列，部分样例已有历史模型输出。
5. 页面速度是航点换算值；没有实际机器人闭环导航验证。
6. 非流式聊天业务接口的 `finish_reason` 仍硬编码为stop，应查看诊断中的真实后端终止原因。
7. WSL字体修复读取本机 `/mnt/c/Windows/Fonts/`；其他系统需要可用的中文字体。
8. 启动时出现过Triton编译信息，现有输入可运行，不代表所有输入形状均已验证。

早期2B业务诊断与当前4B仿真导航实验属于不同验证范围。AWQ、DART及75%组合实验现已完成；投机解码、本地训练、真实机器人导航和全量1839条评测尚未完成，不作为已取得成果。量化最新进展以上方2026-11-21最终汇总为准；四组组合的历史结果见[2026-11-09进展报告](reports/project_progress_20261109.md)。
# 数据公开（2026-11-10）

[固定150条导航任务与同100条名单](datasets/navigation_20261110/README.md)已整理，另含8条训练轨迹、32个校准输入的标注/来源/哈希及历史数据清单。场景与渲染图遵循Matterport授权渠道获取；公开包附原协议和可验证的子集恢复脚本。
