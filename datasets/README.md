# 案例、轨迹和校准数据

[项目首页](../README.md) · [数据来源与许可](navigation_20261110/README.md) · [实验结果](../reports/README.md) · [准备仿真环境](../docs/navigation_reproduction.md#环境与授权数据)

## 哪 100 条路线？

从 R2R_VLNCE_v1-3 的 `val_unseen` 中固定 150 条开发案例。常用的 100 条是其中的前两批，每批 50 条。跨配置复用相同任务便于逐例对照。官方完整评测集有 1,839 条，本仓库的结果只覆盖开发子集。

| 用途 | 文件 | 可核对的内容 |
|---|---|---|
| 最初的 150 例与组合实验 | [完整标注](navigation_20261110/val_unseen150.json) · [分批名单](navigation_20261110/selection.json) | 指令、起点、目标、参考路径与案例顺序 |
| 常用的百例对照 | [运行名单](../data/baseline/navigation_repair_20261112/original100.json) · [划分记录](../data/baseline/navigation_repair_20261112/manifest.json) | `episodes` 与 `selection.json` 的 `same100` 逐项一致，`trajectory_ids` 给出对应轨迹号 |
| W8A8 四例筛选与百例验证 | [实验协议](../setup/reproduction/navigation_20261208/w8a8/protocol.json) | `four` 中的 4 条和 `windows` 中的 96 条合起来正好覆盖固定 100 条，每例一次 |
| 权重量化校准 | [8 条训练轨迹](navigation_20261110/calibration_train8.json) · [32 个输入](navigation_20261110/calibration_inputs32.json) · [校准协议](navigation_20261110/calibration_protocol.json) | 使用独立训练场景，避免把开发案例用于权重校准 |

`datasets/` 保存公开数据说明和标注。`data/baseline/` 下保留实验脚本实际读取的固定名单。权重、Matterport3D 场景、渲染图像和完整日志需要另行准备。

## 无需模型，核对名单

在仓库根目录运行下列 Python 代码。输出 `100 cases, same order` 说明三份记录中的案例顺序一致。

```python
import json
from pathlib import Path

selection = json.loads(Path("datasets/navigation_20261110/selection.json").read_text(encoding="utf-8"))
roster = json.loads(Path("data/baseline/navigation_repair_20261112/original100.json").read_text(encoding="utf-8"))
assert selection["development_pool150"][:100] == selection["same100"] == roster["episodes"]
assert len(set(roster["episodes"])) == 100
print("100 cases, same order")
```

进一步核对案例与轨迹配对、逐请求耗时和四组 W8A8 结果，运行[公开数据复核脚本](../checks/verify_w8a8_release.py)。
