# 视觉处理与 Token 选择

| 要解决的问题 | 代码 | 如何验证 |
|---|---|---|
| 避免重复解码与预处理 | [JPEG 与预处理缓存](navigation_w4a8_jpeg_preprocess_next_20261204.py) · [像素传输](navigation_w4a16_fast_pixels_20261205.py) | [案例边界](../evaluation/run_navigation_vision_evaluator_20261204.py) |
| 仅编码未命中的图像，按原顺序恢复特征 | [适用条件](navigation_w4a16_visual_miss_20261205.py#L23-L37) · [特征组装](navigation_w4a16_visual_miss_20261205.py#L121-L189) | [保持完整历史的百例对照](../../reports/navigation_w8a8_20261207.md) |
| 减少上层语言模型处理的视觉位置 | [DART GPU 选择器](navigation_fp16_dart75_selector_20261207.py#L11-L97) · [注意力选择](navigation_stage2_selection.py) · [KV 布局](navigation_dart_kv_layout.py) | [FP16 与 DART](../../reports/navigation_fp16_dart75_same100_20261207.md) |

图像复用保留全部历史 Token。裁剪会改变后续语言层看到的输入，需另外核对选位和闭环导航质量。[复现指南](../../docs/navigation_reproduction.md#准备历史运行目录)
