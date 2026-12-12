# 早期 2B 图片问答与视频服务

[项目首页](../README.md) · [启动与验证](../docs/demo_2b.md) · [单帧测试报告](../reports/baseline_report_20261024.md) · [4B 导航代码](../checks/README.md)

这里保留早期业务服务的原始目录层级，便于沿用安装路径。单卡演示使用 Qwen3-VL-2B-Instruct。内层项目文档中的 32B 多卡方案属于原始部署说明。要了解后续 4B 导航、量化内核和百例实验，请从[代码导读](../checks/README.md)开始。

| 层级 | 源码入口 | 功能 |
|---|---|---|
| 浏览器 | [Gradio](Qwen3VL-main/app/vln_webui.py) | 视频送帧、控制任务、显示返回的导航结果 |
| 服务 | [FastAPI](Qwen3VL-main/app/main.py) · [导航接口](Qwen3VL-main/app/vln_api.py) | 接收请求，管理导航任务 |
| 导航逻辑 | [采样](Qwen3VL-main/app/vln/frame_sampler.py) · [提示词](Qwen3VL-main/app/vln/prompts.py) · [推理流程](Qwen3VL-main/app/vln/inference_pipeline.py) · [航点解析](Qwen3VL-main/app/vln/waypoint_parser.py) | 从视频帧生成模型输入，解析动作和航点 |
| 模型 | [客户端](Qwen3VL-main/app/engine.py) · [单卡启动脚本](../scripts/start_lmdeploy_2b.sh) | 业务服务通过 HTTP 调用独立的 LMDeploy 推理进程 |

[原始项目说明](Qwen3VL-main/README.md) · [该子目录的许可证](Qwen3VL-main/LICENSE)
