# 服务启动、仿真与本地回放

[项目首页](../README.md) · [4B 环境和授权数据](../docs/navigation_reproduction.md) · [实验控制器和内核](../src/README.md) · [2B 演示](../docs/demo_2b.md)

历史启动脚本按原目录查找输入和模块。要运行这些脚本，请先从 Git 克隆根目录执行 `python -B scripts/prepare_replay.py ../vln-replay`，再进入新建的 `../vln-replay`。详情见[准备历史运行目录](../docs/navigation_reproduction.md#准备历史运行目录)。离线复核可以直接在源码仓库执行。

## 选择入口

| 想做什么 | 从哪里开始 |
|---|---|
| 手头没有 GPU，只想核对结果 | 在仓库根目录运行 `python -B checks/verify_w8a8_release.py`，无需启动服务。 |
| 准备 Habitat | 依次参考[环境管理](setup_habitat_manager.sh)、[仿真环境](install_habitat_environment.sh)、[任务环境](install_habitat_task_environment.sh)。先按[复现指南](../docs/navigation_reproduction.md#环境与授权数据)恢复外部源码并检查路径。 |
| 新跑一组 4B 导航 | 按[闭环评测步骤](../docs/navigation_reproduction.md#服务入口与新一轮闭环)启动模型服务，再用[任务环境入口](run_habitat_task_python.sh)执行评测。 |
| 查第 7 批的运行方式 | 各量化格式有[专用 Python 入口](../docs/navigation_reproduction.md#2026-年-12-月百例专项)，文件名含日期。早期 `start_simplevln_*` 脚本使用不同的配置。 |
| 启动 2B 图片问答或视频演示 | 按[演示步骤](../docs/demo_2b.md)分别启动 [LMDeploy](start_lmdeploy_2b.sh)、[FastAPI](start_business_api.sh) 和 [Gradio](start_webui.sh)。 |

## 回放本地导航日志

已有评测目录时，用[回放服务](serve_navigation_replay.py)读取保存的画面、模型回答和动作。它不发起新推理。公开仓库只含整理后的评测数据，回放还需要本地的逐步日志和原始画面。

以下示例在准备好的历史运行目录执行。将 `logs/your_run/batch_01` 换成自己的评测批次目录，按终端选择一条命令。

```bash
bash scripts/start_navigation_replay.sh logs/your_run/batch_01
```

```powershell
.\scripts\start_navigation_replay.ps1 -Run 'logs/your_run/batch_01'
```

打开 [本地回放页](http://127.0.0.1:8766/)，按案例号搜索，或筛选成功和失败的路线。画面对应执行动作前的观测，距离和碰撞对应执行后的状态。页面单独显示最终画面。

**读回放时注意动作步与请求数。** 早期 6 条教学案例共 751 个动作步，其中 204 次实际调用了模型。其余 547 步从队列取动作，把这些步骤的零秒值计入模型耗时会低估延迟。
