# 单元测试与行为回归

在仓库根目录运行 `python -B checks/check_navigation_reproduction_unit.py`。这个兼容入口调用[标准库测试](check_navigation_reproduction_unit.py)，覆盖冻结输入、哈希检查、恢复工具和固定名单。

运行 `python -B tests/test_replay_layout.py` 可以在临时目录重建历史路径、比对 SHA256、执行旧版离线检查，并确认已有目录拒绝覆盖。需要 Git 克隆和约 100 MB 临时空间。

其他测试保留实验当时的同目录导入方式。在[独立运行目录](../docs/navigation_reproduction.md#准备历史运行目录)中按原文件名执行，例如 `python -B checks/check_navigation_dart_selection_unit.py` 需要 PyTorch。可按主题选择：

- [DART 选位](check_navigation_dart_selection_unit.py)与[第二阶段 KV 长度及 DeepStack](check_navigation_stage2_runtime.py)
- [DART 评测恢复](check_navigation_dart_recovery_controller_unit.py)与[逐例审计](check_navigation_dart_audit_unit.py)
- [动作解析回退](check_fallback_stop.py)与[闭环控制](check_closed_loop_controls.py)
