# 复现 SimpleVLN 4B 导航实验

[项目首页](../README.md) · [核心代码](../src/README.md) · [实验结果](../reports/README.md) · [环境清单](../setup/README.md) · [2B 视频演示](demo_2b.md)

## 选择复现范围

| 目标 | 需要准备 | 能验证什么 |
|---|---|---|
| [离线复核 W8A8](../RELEASE_NOTES.md#不用-gpu-复核百例结果) | Python 3.10+，公开仓库 | 复算 4 组百例的 SR、SPL、时延、峰值显存和降幅 |
| [检查已有源码](#在干净副本检查代码) | Python 3.10+，Git 克隆 | 校验清单内的源码哈希、本地依赖和恢复工具 |
| [新跑一组闭环导航](#环境与授权数据) | GPU、独立环境、授权场景、模型权重 | 准备数据和模型，按[示例](#服务入口与新一轮闭环)生成新的 FP16 运行记录 |
| [追溯历史实验](#2026-年-12-月百例专项) | 读取归档只需浏览器。完整重跑还需匹配的本地文件 | 查[11 月系统测量](#2026年11月量化时延研究归档)和 12 月各格式的原始入口、协议及结果 |

下面的离线复核和静态检查从仓库根目录运行。只想验证公开样本时，到这里运行这一条即可。

```bash
python -B checks/verify_w8a8_release.py
```

看到 `PASS: four published 100-case results and latency reductions verified.` 即表示公开样本与已发布汇总一致。原始图像、逐步输出和完整轨迹未随仓库分发，离线脚本无法重新模拟这些导航过程。

## 在干净副本检查代码

### 本地静态检查

使用 `git clone` 得到的副本执行下面两条命令。第一条依赖 Git 跟踪信息，下载的源码 ZIP 不含该信息。这两条命令无需联网或 GPU。

```bash
python -B checks/check_navigation_repository.py --require-tracked
python -B checks/check_navigation_reproduction_unit.py
```

## 准备历史运行目录

源码按职责存放在 [src/](../src/)、[benchmarks/](../benchmarks/)、[experiments/](../experiments/) 等目录。历史脚本依赖同目录导入、子进程路径和文件哈希。要运行它们，在 Git 克隆根目录生成一份独立副本。只复算公开结果时可以跳过这一步。

```bash
python -B scripts/prepare_replay.py ../vln-replay
cd ../vln-replay
python -B checks/check_navigation_repository.py
```

[准备脚本](../scripts/prepare_replay.py)按[迁移清单](../setup/reproduction/layout.sha256)校验文件，在新目录中恢复原先的 `checks/` 和 `setup/` 路径。它也将 [demo/](../demo/) 中的服务还原到 `Qwen3VL-main/Qwen3VL-main/`，供下文的安装命令和历史脚本使用。它只复制 Git 跟踪的实验材料，目标目录必须尚不存在。副本不含 Git 元数据、权重、场景、外部源码或私人日志。切换版本后请另建副本。

[内核路径对照表](../setup/reproduction/kernel_paths.tsv)的 `source_path` 是仓库内的位置，`replay_path` 是实验脚本使用的旧路径。例如 [W8A8 的 linear.py](../src/kernels/w8a8/linear.py) 在副本中恢复为 `checks/navigation_w8a8_kernels_20261207.py`。准备脚本同时恢复它导入的 DP4A 模块和其他内核的 CUDA、C++ 源文件。可以在仓库根目录运行 `python -B tests/test_replay_layout.py`，用临时副本检查路径、源码哈希和离线复算。

**后续命令都在这个副本内执行**，包括在新终端启动服务时。文中可点击的源码链接指向 GitHub 上的新位置。若沿用已有资源，请在副本中配置对应路径。第七批 W8A8 的 [旧输入检查](../src/runtime/services/serve_navigation_precision_newsystem_20261201.py#L47-L52)还依赖历史日志中的 `input_701.json` 和 `input_2815.json`，单靠目录重建无法恢复这些私有记录。

### 恢复外部源码

准备重跑实验时再执行下列命令。第一条会联网下载并写入缺失的外部文件，第二条将这些文件纳入检查。

```bash
python -B checks/restore_navigation_sources.py --restore
python -B checks/check_navigation_repository.py --require-external
```

检查器只解析和编译 Python 语法，核对交付清单、静态本地依赖、源码字节和冻结引用。它不会运行被检查脚本，亦不会调用那些可能在导入时创建目录、加载框架或停止服务的旧脚本。输出中的 `data_and_model_artifacts_not_validated` 明确列出尚未验证的数据和模型资产。

`restore_navigation_sources.py` 默认只检查，缺文件返回非零；`--restore` 下载缺失文件。下载后先核对 SHA256，再写入指定位置；已存在但内容不符时直接拒绝覆盖。固定来源见 `setup/reproduction/external_sources.json`：

| 依赖 | 固定版本与用途 |
|---|---|
| SimpleVLN 的 `eval/vln/eval.py` | commit `a450c57cff323587f54b0654c8e20e530a7202ac`；原提示词、历史采样和动作解析 |
| VLN-CE 的 `task.py`、配置、许可证 | commit `729d141b2ee10628061ada74dd3a5b9f70faeba5`；Habitat 数据集模块 |
| RL/SFT 模型元信息 | 仓库内固定的模型 revision 和文件清单；恢复到旧下载器要求的位置 |
| Habitat-Lab 源码压缩包 | v0.1.7 标签加固定 SHA256；仅指定 `--habitat-lab` 时获取 |

运行时代码仍使用原来的 `tmp/habitat_setup/...` 路径，恢复工具填补该路径，不改冻结代码。外部源码由相应上游项目提供，保留其许可证和归属；本项目的代码许可不会替代第三方许可。

## 环境与授权数据

实际实验运行在 Linux x86_64 或 WSL2 Ubuntu。三个环境必须隔离：

| 环境 | 关键版本 | 路径约定 |
|---|---|---|
| 推理 | Python 3.12，torch 2.5.1+cu121，LMDeploy 0.11.1，Transformers 4.57.6，Triton 3.1.0 | `~/.venvs/project2` |
| 量化与张量预处理 | torch 2.8.0，Transformers 4.57.3，llmcompressor 0.9.0，compressed-tensors 0.13.0 | `~/.venvs/project2-quant312` |
| Habitat | Python 3.6.15，Habitat-Sim/Lab 0.1.7，NumPy 1.19.5，CPU torch 1.10.2 | `~/.local/share/project2-habitat/mamba/envs/vlnce-017` |

先在 Linux 或 WSL2 中安装 `uv` 并确认 NVIDIA 驱动可用。以下步骤仅在独立环境中执行。历史实验的路径约定见上表。

**推理环境**使用[固定依赖](../setup/inference-requirements.txt)，无需安装视频演示的 Gradio 环境。

```bash
uv venv --python 3.12.14 ~/.venvs/project2
uv pip install --python ~/.venvs/project2/bin/python torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install --python ~/.venvs/project2/bin/python -r setup/inference-requirements.txt -e ./Qwen3VL-main/Qwen3VL-main
~/.venvs/project2/bin/python checks/check_gpu.py
~/.venvs/project2/bin/python checks/check_inference_imports.py
```

**量化环境**按照[依赖锁](../setup/navigation-quant-lock.txt)安装，直接依赖见[版本要求](../setup/navigation-quant-requirements.txt)。旧的 `setup_navigation_quant.sh` 会改写锁文件。

```bash
uv venv --python 3.12.14 ~/.venvs/project2-quant312
uv pip install --python ~/.venvs/project2-quant312/bin/python -r setup/navigation-quant-lock.txt
```

在独立复现机器上，Habitat 的准备顺序是：

```bash
python -B checks/restore_navigation_sources.py --restore --habitat-lab
bash scripts/setup_habitat_manager.sh
bash scripts/install_habitat_environment.sh
bash scripts/install_habitat_task_environment.sh
```

这些安装脚本会安装软件或检查依赖导入，不属于上述静态验收命令。渲染采用 `LIBGL_ALWAYS_SOFTWARE=1` 和 llvmpipe。旧二进制的系统兼容问题需单独诊断，不能通过更换版本后继续声称完全相同的执行环境。

按 [VLN-CE 官方数据说明](https://github.com/jacobkrantz/VLN-CE#data)获取 `R2R_VLNCE_v1-3.zip`，按官方授权渠道获取 Matterport3D 场景；许可和来源见[数据说明](../datasets/navigation_20261110/README.md)。将场景放到 `data/scene_datasets/mp3d/<scene>/<scene>.glb` 和同目录 `.navmesh`。

```bash
python -B checks/restore_navigation_frozen_inputs.py --archive /path/to/R2R_VLNCE_v1-3.zip
```

此命令校验官方压缩包，恢复原校准 8 条训练轨迹、历史 200 条标注子集及所需清单，并核对原 gzip 文件哈希。历史计划含 200 条，实际已报告开发池只使用前三批 150 条，本次同 100 条为前两批；恢复第四批不代表执行过第四批。它不会恢复或复制场景、图像、张量、权重或历史结果。若 gzip 字节与冻结值不符，应核对 Python/zlib 环境，不能改旧哈希绕过检查。

## 模型整理与校准输入

在独立的复现目录中准备模型。只跑 FP16 闭环时，完成下面的模型下载与适配即可跳到[服务入口](#服务入口与新一轮闭环)。源模型 RL revision 固定为 `4078dab77f3c93a0711b57549ac54a59c1c1e1ea`：

```bash
python checks/download_simplevln_rl.py
python checks/prepare_simplevln_serving.py --variant RL
```

下载器校验模型文件并写 `source_manifest.json`；整理脚本为权重建立硬链接，转换 Transformers 配置字段，并写 `serving_adapter.json`。模型源目录和整理目录应位于支持硬链接的同一文件系统。不要手动对硬链接权重原地修改。

### 重新量化时准备校准输入

恢复校准清单和场景后，单独执行仿真，生成原作者格式的 RGB 输入。

```bash
env -u DISPLAY LIBGL_ALWAYS_SOFTWARE=1 bash scripts/run_habitat_task_python.sh checks/capture_navigation_calibration.py
~/.venvs/project2-quant312/bin/python checks/prepare_navigation_awq_learning.py --output data/calibration/navigation_awq_learning_20261104/processed
```

第一条产生 `data/calibration/navigation_awq_v1/samples.json` 和 JPEG；第二条产生 `00.pt` 至 `31.pt`、manifest 和 provenance。每轨迹采集四个时刻，共 32 个输入，参考路径只用于训练集观测采集。图像/提示词清单见 `datasets/navigation_20261110/calibration_inputs32.json`，张量清单见 `prepared_tensor_manifest.json`。应逐项核对 ID、顺序、图像 SHA256 和张量语义；渲染或序列化环境变化可能导致字节不同，不能更改冻结哈希把新输入冒充旧输入。固定输入计时还会严格校验 `samples.json` 的原始字节。

新工具已从公开冻结清单恢复必需元信息，因此无需为了本轮重建再运行旧 `prepare_navigation_quant_data.py` 或 `prepare_navigation_stage2.py`。后者会试图写入已存在的冻结执行配置。

## 量化和格式转换

以下命令对应早期 AWQ 和 GPTQ 的 W4A16 示例，需要加载模型并使用 GPU。W8A8 的权重配方和转换入口见[量化与格式转换说明](navigation_optimization.md#哪些参数来自量化哪些改动发生在推理时)。AWQ 和 GPTQ 共用同一组 32 个输入、FP16 舍入后的源权重及冻结配方；目标模型和日志目录必须为空。

```bash
~/.venvs/project2-quant312/bin/python checks/quantize_navigation_awq_learning.py --config setup/navigation-awq-learning-20261104.json
~/.venvs/project2-quant312/bin/python checks/convert_navigation_awq_learning.py --source models/SimpleVLN_Qwen3VL_4B_RL_AWQ_CT_learning_20261104 --output models/SimpleVLN_Qwen3VL_4B_RL_AWQ_learning_20261104
~/.venvs/project2-quant312/bin/python checks/quantize_navigation_gptq_stage2.py --config setup/navigation-gptq-stage2-20261109.json
~/.venvs/project2-quant312/bin/python checks/convert_navigation_gptq_stage2.py --source models/SimpleVLN_Qwen3VL_4B_RL_GPTQ_CT_stage2_20261109 --output models/SimpleVLN_Qwen3VL_4B_RL_GPTQ_stage2_20261109
```

保留量化元数据、转换审计和 kernel 接入证据。转换成功不代表导航精度验收成功。已有目录不应删除后重跑来覆盖历史证据。

## 服务入口与新一轮闭环

入口对应关系如下；一次只启动一个服务。

| 路线 | 入口 |
|---|---|
| 第二阶段 FP16/AWQ/GPTQ/FastV/SparseVLM | `checks/serve_navigation_stage2.py --group <group> --run-dir <新日志目录>` |
| 第一阶段 C，DART75 | `bash scripts/start_simplevln_rl_dart_learning.sh 0.75 navigation` |
| 第一阶段 D，AWQ+DART75 | `bash scripts/start_simplevln_rl_awq_dart.sh 0.75` |
| 九组编排 | [run_navigation_stage2_validation.py](../experiments/run_navigation_stage2_validation.py)、[run_navigation_stage2_screen.py](../experiments/run_navigation_stage2_screen.py) |
| 中断恢复 | [resume_overnight_batch.py](../experiments/resume_overnight_batch.py)、[resume_navigation_dart150.py](../experiments/resume_navigation_dart150.py)、[audit_navigation_dart_recovery.py](../checks/audit_navigation_dart_recovery.py) |

第一阶段 D 有专用组合运行时和模块映射。第二阶段量化组保留 keep=1.0 的边界，不通过修改阶段二入口来替代 D 组。恢复脚本必须配套原运行目录、进程身份记录和审计证据；干净克隆不能凭汇总报告“恢复”一个不存在的历史进程。

下面以第二阶段 FP16 为例，展示从干净副本发起闭环评测的流程。这组命令使用第二阶段配置。第 5 批 FP16 和第 7 批量化的入口见[12 月专项](#2026-年-12-月百例专项)。先生成独立清单，这一步仅写元数据。

```bash
python -B checks/prepare_navigation_reproduction.py --group fp16 --count 100 --output data/reproduction/fp16_same100
```

确认 GPU 空闲后，在终端一启动服务。

```bash
~/.venvs/project2/bin/python checks/serve_navigation_stage2.py --group fp16 --run-dir logs/reproduction_fp16_service
```

终端二依次执行两批，使用原作者策略 `--policy memory`：

```bash
env -u DISPLAY LIBGL_ALWAYS_SOFTWARE=1 bash scripts/run_habitat_task_python.sh checks/run_simplevln_diagnostic.py --policy memory --manifest data/reproduction/fp16_same100/batch_01.json --output logs/reproduction_fp16/batch_01
env -u DISPLAY LIBGL_ALWAYS_SOFTWARE=1 bash scripts/run_habitat_task_python.sh checks/run_simplevln_diagnostic.py --policy memory --manifest data/reproduction/fp16_same100/batch_02.json --output logs/reproduction_fp16/batch_02
```

对 AWQ/GPTQ 使用相应 `--group` 和各自新输出目录；C/D 清单生成器支持 `dart75`、`awq_dart75`，服务使用上表专用入口。此独立入口保留案例成员和顺序，生成新结果，不伪造旧控制器的验收记录。第一阶段与第二阶段性能配置不同，不能混作纯算法速度对照。

固定输入计时入口为 `run_navigation_quant_timing.py`、`run_navigation_quant_attribution.py`、`probe_navigation_quant_bottlenecks.py`；三者调用的 `prepare_input` 已包含在仓库。它们需要校准 JPEG、原始样本 JSON、全部对应模型和指定环境，也会启动服务或访问 GPU，不属于静态检查。

SR/SPL 保留全部固定案例作为分母；延迟只统计真实模型请求，排除预热和队列动作的零秒记录。历史报告的完整重新审计还需要原始逐步日志、运行时 trace 和显存采样；源码交付不替代这些证据。

## 2026年11月量化时延研究归档

[量化总结](../reports/quantization_summary_20261121.md)包含九组完整精度比较及后续 W4A16 系统优化，两轮分别标注条件。新增源码保持实测时的原字节，相关 `.gitattributes` 禁用换行转换以保留审计中的 SHA256。上传和静态检查没有重跑 GPU 实验。

| 用途 | 入口或文件 |
| --- | --- |
| 固定输入时延研究 | [run_navigation_latency_study_20261120.py](../benchmarks/run_navigation_latency_study_20261120.py) |
| 统一系统优化服务 | [serve_navigation_latency_20261120.py](../src/runtime/services/serve_navigation_latency_20261120.py) |
| 进程内执行与 IPC | [navigation_latency_inprocess_20261120.py](../src/runtime/navigation_latency_inprocess_20261120.py)、[navigation_latency_ipc_20261120.py](../src/runtime/navigation_latency_ipc_20261120.py) |
| 固定历史输入准备与回放 | [prepare_navigation_latency_replay_20261120.py](../benchmarks/prepare_navigation_latency_replay_20261120.py)、[run_navigation_latency_replay_20261120.py](../benchmarks/run_navigation_latency_replay_20261120.py) |
| 导航质量复测 | [run_navigation_latency_navigation_20261120.py](../experiments/run_navigation_latency_navigation_20261120.py) |
| 结果审计 | [summarize_navigation_latency_20261120.py](../experiments/analysis/summarize_navigation_latency_20261120.py)、[summarize_navigation_latency_replay_20261120.py](../benchmarks/summarize_navigation_latency_replay_20261120.py) |
| 冻结会话配置 | `setup/reproduction/latency_20261120/sessions/` |
| 原协议与冻结 launch 表 | `setup/reproduction/latency_20261120/protocols/`、`frozen_launch_tables/` |
| 新版三组各 20 条结果凭据 | `setup/reproduction/latency_20261120/native20/` |
| 用户停止的候选研究 | `setup/reproduction/latency_20261120/interrupted_w4_stable/` |

归档副本的原路径、字节数和 SHA256 见 [archive_manifest.json](../setup/reproduction/latency_20261120/archive_manifest.json)。历史 JSON 内的 `logs/` 路径保持不变以保留证据，不代表克隆后这些日志自动存在。三组 `native20` 文件包含逐例结果和历史轨迹一致性比较；完整轨迹及逐请求原始文件仍在本地。

重做固定输入比较前，先按前文恢复模型、校准 JPEG、样本清单与环境。历史会话配置引用原 `repair_execution_audit.json` launch 表；可从归档清单找到两个 `frozen_launch_tables` 副本，核对 SHA256 后复制到相应 `source` 路径。若目标已有文件，必须核对相同字节，不覆盖不同内容。该操作恢复的是小型配置凭据，不是历史运行日志。

在数据、权重和冻结 launch 表都准备好后，可使用新的空输出目录运行确认配置：

```bash
~/.venvs/project2/bin/python -B -u checks/run_navigation_latency_study_20261120.py \
  --session-config setup/reproduction/latency_20261120/sessions/sessions_system_confirmation_reverse_v1.json \
  --output logs/reproduction_latency_confirmation_20261121 \
  --http-mode nonstream --cells 0_18 0_64 1_18 1_64 \
  --warmups 2 --repeats 10 --idle-seconds 1 --base-port 24810
```

这会加载模型并运行 GPU 测量，应确保没有其他任务争用 GPU，不复用已有结果目录。历史冻结表和固定输入与原环境绑定；环境或输入变化时，应作为新的实验记录，不更改旧哈希来绕过验证。343 条回放和原始结果重新审计还依赖本地历史轨迹、输入及固定实验目录，不能仅凭归档摘要在干净克隆中重建。

候选代码并非全部已通过落地验证。宽 W4 内核部分输出不一致；视觉缓存未通过严格特征一致性检查；稳定 W4 全配置比较因用户要求收尾而中断。新的 INT8 prefill 仅有微基准和静态结果，完整模型适配器尚未执行。各候选协议、失败记录和源码保留用于研究追溯，正式结论以总结中已完成的匹配实验为准。


## 2026 年 12 月百例专项

固定名单保存在 [original100.json](../data/baseline/navigation_repair_20261112/original100.json)。每个配置使用同一组案例号和轨迹号。下列入口对应当时冻结的环境、代码和配置。第一轮 W4A8 专项在同 20 例后补跑 80 例，后续专项的筛选与百例复用范围见各报告。

| 实验 | 运行记录对应的代码 | 结果处理 | 实测报告 |
|---|---|---|---|
| 第 5 批 · 统一系统九组 | [运行控制器](../experiments/run_navigation_precision_newsystem_20261201.py) | [汇总脚本](../experiments/analysis/summarize_navigation_precision_newsystem_20261201.py) | [百例报告](../reports/navigation_precision_newsystem_same100_20261201.md) |
| 第 6 批 · W4A8 首轮 | [运行控制器](../experiments/run_navigation_quant_20261201.py) | [汇总脚本](../experiments/analysis/summarize_navigation_quant_20261201.py) | [百例报告](../reports/navigation_w4a8_same100_20261201.md) |
| 第 7 批 · W4A8 后续优化 | [运行控制器](../experiments/run_navigation_w4a8_winner100_20261205.py) | [汇总脚本](../experiments/analysis/summarize_w4a8_winner100_20261205.py) | [百例报告](../reports/navigation_w4a8_winner100_20261205.md) |
| 第 7 批 · W4A16 | [运行控制器](../experiments/run_w4a16_selected_same100_20261206.py) | [汇总脚本](../experiments/analysis/summarize_w4a16_selected_same100_20261206.py) | [百例报告](../reports/navigation_w4a16_selected_same100_20261206.md) |
| 第 7 批 · W4A4 | [运行控制器](../experiments/run_navigation_w4a4_selected_same100_20261206.py) | [汇总脚本](../experiments/analysis/summarize_navigation_w4a4_selected_same100_20261206.py) | [百例报告](../reports/navigation_w4a4_selected_same100_20261206.md) |
| 第 7 批 · W8A16 | [运行控制器](../experiments/run_navigation_w8a16_20261207.py) | [汇总脚本](../experiments/analysis/summarize_navigation_w8a16_20261207.py) | [百例报告](../reports/navigation_w8a16_20261207.md) |
| 第 7 批 · W8A8 | [筛选与百例验证](../experiments/run_navigation_w8a8_20261207.py) | [汇总脚本](../experiments/analysis/summarize_navigation_w8a8_20261207.py) | [百例报告](../reports/navigation_w8a8_20261207.md) |
| FP16 + DART 75% | [四例筛选](../experiments/run_navigation_fp16_dart75_opt_20261207.py) · [百例验证](../experiments/run_fp16_dart75_same100_verified_20261207.py) | [汇总脚本](../experiments/analysis/summarize_fp16_dart75_same100_20261207.py) | [百例报告](../reports/navigation_fp16_dart75_same100_20261207.md) |

可直接下载[机器可读汇总](../reports/project_progress_20261208.json)和[逐案例 CSV](../reports/navigation_same100_cases_20261208.csv)。CSV 按轮次、配置和版本记录成功、SPL、有效请求数与案例内的分位数。每组有 100 行，跨轮比较会再次列出复用的基线。按组平均成功标记和 SPL 可复核表中导航质量。汇总表的单步延迟 P50/P95 则需合并所有有效请求后计算，逐例分位数不能直接平均得到该值。

[冻结配置索引](../setup/reproduction/navigation_20261208/archive_manifest.json)记录选定的协议与入选配置。历史控制器会核验模型及源码 SHA256、有效引擎配置、案例身份和已接受的运行记录。完整重跑还需要匹配的权重、授权的 Habitat 场景、历史输入和本地运行目录。历史报告中的同名详细 JSON 和 `logs/` 来源由项目本地保留。DART 百例按模拟器实际执行顺序核对逐请求计时，再按案例号和轨迹号配对；归档中的校验修订保留了首批已完成的导航证据。
