# Qwen3-VL 2B 图片问答与视频演示

[项目首页](../README.md) · [启动与验证](../docs/demo_2b.md) · [单帧测试报告](../reports/baseline_report_20261024.md) · [4B 导航代码](../src/README.md)

这个演示在单张 RTX 4070 Ti 上运行 Qwen3-VL-2B-Instruct。浏览器把录制的视频帧发给 FastAPI，服务调用 LMDeploy 并返回动作和航点。视频按原顺序播放，预测的动作不会改变下一帧。要看模型如何在仿真中控制下一步，请转到 [4B 闭环导航](../src/README.md)。

## 从一帧视频读懂服务

| 层级 | 源码入口 | 功能 |
|---|---|---|
| 浏览器 | [Gradio](app/vln_webui.py) | 视频送帧、控制任务、显示返回的导航结果 |
| 服务 | [FastAPI](app/main.py) · [导航接口](app/vln_api.py) | 接收请求，管理导航任务 |
| 模型输入 | [采样](app/vln/frame_sampler.py) · [提示词](app/vln/prompts.py) · [推理流程](app/vln/inference_pipeline.py) | 选择视频帧，组合画面和指令 |
| 模型调用 | [客户端](app/engine.py) · [单卡启动脚本](../scripts/start_lmdeploy_2b.sh) | 通过 HTTP 调用独立的 LMDeploy 推理进程 |
| 结果处理 | [航点解析](app/vln/waypoint_parser.py) · [画面叠加](app/vln/visualizer.py) | 校验动作和航点，在画面上展示结果 |

## 代码来源与本项目改动

演示基于老师提供的 Qwen3VL 服务，沿用原有 FastAPI、Gradio 和视频处理框架。[原项目说明](README.original.md)与[部署文档](DEPLOY.md)描述 32B 多卡方案，原代码的版权声明和 MIT 许可见 [LICENSE](LICENSE)。

本项目将推理服务适配到单卡 2B 环境，增加了[提示词版本切换](app/vln/prompts.py)和[推理诊断记录](app/vln/inference_pipeline.py)。当模型回答无法解析或首帧尚无结果时，服务保持停止。可以对照[修复记录](../reports/fallback_stop_fix_20261019.md)和[离线回归用例](../tests/check_fallback_stop.py)查看触发条件和验证范围。

## 运行演示

按[单卡运行指南](../docs/demo_2b.md)准备历史运行目录，再依次启动 LMDeploy、FastAPI 和 Gradio。准备脚本会自动恢复旧脚本需要的目录结构。
