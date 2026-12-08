# W4A8 四组20条复用审计（2026-12-01）

审计通过：四组各20条可复用；各自补齐同一固定100名单中不重叠的80条，共新增320次案例评估。旧系统100条只用于身份核验，不复用旧时延。

| 配置 | 成功/案例 | SR | SPL | 原始HTTP P50/P95（秒） | 整卡峰值MiB | 请求数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| awq_old_w4a8 | 14/20 | 70% | 0.6522 | 0.899921/0.937339 | 7324 | 866 |
| awq_candidate | 14/20 | 70% | 0.6522 | 0.707939/0.743613 | 11464 | 866 |
| gptq_old_w4a8 | 12/20 | 60% | 0.4941 | 0.895061/0.957229 | 7730 | 943 |
| gptq_candidate | 12/20 | 60% | 0.4941 | 0.668612/0.771303 | 11014 | 943 |

已从原始steps.jsonl、timing文件和整卡采样CSV重算质量、真实请求分位数、分阶段GPU事件计时、实际Decode前向次数；逐请求和逐案例证据在同名JSON。已核对服务/控制器快照和当前文件SHA、模型权重与配置SHA、候选表SHA、原固定输入完成凭据。

effective receipt确认实际为进程内Engine＋UniExecutor、prefill_interval=2、完整Prefill 3072、session_len=4096、batch/TP/DP=1、FP16 KV 64×64、Decode CUDA Graph、无前缀缓存及Token压缩。launch请求enable_mp_engine=True，运行时有效值为False。

自然EOS策略保持temperature=0.3、top_p=0.95、max_tokens=512、seed=7、400步预算，原作者图像历史与动作解析规则保持原SHA。

两种权重各自原版/优化版的20条初始输入、动作、模型输出及完整语义轨迹全部一致；100条须补齐后重新核验。优化版保留W4数值与A8规则，额外3465 MiB常驻INT8执行缓存，仅替换Prefill线性层路径，Decode沿用原W4A8。

HTTP统计仅含实际导航模型请求，排除预热和动作队列零秒。整卡显存采样窗口为评测器生命周期，包含其两次预热与环境初始化，排除模型启动、显式形状预热和最终flush。每批窗口及原始CSV保留；合并时用原始有效请求重算分位数。视觉/语言/模型Prefill是各自CUDA事件区间，模型Prefill并非前两项中位数之和；Decode按实际前向数加权，不能用返回Token数替代。

冻结文件全集及SHA见JSON的frozen_sources_sha256；新控制器只能扩展名单、恢复和汇总，不修改冻结服务、量化内核、候选表或导航策略。名单文件：data/baseline/navigation_quant_20261201/same100.json、extension80.json。100条属于既有开发案例。
