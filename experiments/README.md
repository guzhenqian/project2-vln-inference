# 导航实验与消融

[准备和冻结方案](protocols/) · [逐例汇总与分析](analysis/) · [完整报告索引](../reports/README.md)

以 W8A8 为例，沿同一条实验记录查看每项决策。

1. **固定对照**　[协议](../setup/reproduction/navigation_20261208/w8a8/protocol.json)固定 AWQ、GPTQ 的权重和[开发案例](../datasets/README.md)。每个算法分别比较原版、仅图像复用、仅内核改动、两者组合、宽分块组合。
2. **选择配置**　[控制器](run_navigation_w8a8_20261207.py#L116-L222)在固定四例上筛选。满足成功数和格式要求后，优先选 P50 最低的方案。冻结配置并补齐 96 例。
3. **读执行记录**　[汇总脚本](analysis/summarize_navigation_w8a8_20261207.py)检查各批记录。[百例报告](../reports/navigation_w8a8_20261207.md)分别列出四例和百例结果。筛选案例包含在百例内。
4. **复算结果**　[公开样本](../reports/w8a8_latency_samples_20261212.json)可用[标准库脚本](../checks/verify_w8a8_release.py)直接核对。完整轨迹比对需原始运行记录。

其他实验可从[统一系统基线](run_navigation_precision_newsystem_20261201.py)、[W4A8 端到端验证](run_navigation_w4a8_winner100_20261205.py)、[FP16 与 DART](run_fp16_dart75_same100_verified_20261207.py)进入。历史控制器需先[恢复运行目录](../docs/navigation_reproduction.md#准备历史运行目录)。
