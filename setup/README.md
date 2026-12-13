# 哪些配置决定了实验结果？

[项目首页](../README.md) · [从零准备环境](../docs/navigation_reproduction.md) · [数据和名单](../datasets/README.md) · [核心代码](../src/README.md)

想复查某个数字，先找对应的实验协议。想自行运行实验，再按下面的环境表安装依赖。

## 查一次实验

以 GPTQ W8A8 为例。[实验协议](reproduction/navigation_20261208/w8a8/protocol.json)记录了案例分组、模型、服务实现和计时约定。[百例报告](../reports/navigation_w8a8_20261207.md)记录测量结果。要看权重从哪里来，分别查 [GPTQ W8](../configs/navigation-gptq-w8-20261110.json) 和 [AWQ W8](../configs/navigation-awq-w8-20261110.json) 的配方。

| 要查的内容 | 入口 |
|---|---|
| 12 月统一系统、五种量化格式与 DART | [配置和筛选记录清单](reproduction/navigation_20261208/archive_manifest.json) |
| 11 月执行器、调度和逐请求回放 | [系统实验归档](reproduction/latency_20261120/archive_manifest.json) |
| 早期算法筛选 | [公共设置](../configs/navigation-stage2-common-20261109.json) · [执行设置](../configs/navigation-stage2-execution-20261109.json) |
| 固定源码、权重版本与数据恢复 | [源码哈希](reproduction/source_inventory.json) · [外部依赖](reproduction/external_sources.json) · [4B RL 元数据](reproduction/simplevln_model_rl.json) · [输入清单](reproduction/frozen_inputs.json) |

## 装哪个环境

| 用途 | 依赖与版本 | 说明 |
|---|---|---|
| 复核 W8A8 公开结果 | Python 3.10+ 标准库 | [复核脚本](../checks/verify_w8a8_release.py)不依赖下面的环境 |
| 4B 推理服务 | [推理依赖](inference-requirements.txt) | Python 3.12，PyTorch 2.5.1，LMDeploy 0.11.1 |
| 重新量化或处理校准张量 | [依赖锁](navigation-quant-lock.txt) · [直接依赖](navigation-quant-requirements.txt) | 独立 Python 环境，PyTorch 2.8.0 |
| Habitat 仿真 | [安装顺序](../docs/navigation_reproduction.md#环境与授权数据) · [任务依赖](habitat-task-torch-requirements.txt) | 与推理进程隔离，使用 Habitat 0.1.7 |
| 早期 2B 视频演示 | [2B 模型清单](../configs/model-manifest.json) · [Gradio 依赖](webui-requirements.txt) | 只运行 4B 评测时无需页面环境 |

`reproduction/` 的历史文件用于按原始字节校验。新实验使用独立输出目录，保留原有路径和 SHA256。`originals/` 保存早期服务修改前的备份。
