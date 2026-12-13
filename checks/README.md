# 环境检查与实验复核

[核心源码](../src/README.md) · [GPU 内核](../src/kernels/) · [测试](../tests/) · [性能基准](../benchmarks/) · [实验报告](../reports/README.md)

在 Git 克隆根目录执行以下命令。只需 Python 3.10+ 标准库，无需下载权重。

```bash
python -B checks/check_navigation_repository.py --require-tracked
python -B checks/check_navigation_reproduction_unit.py
python -B checks/verify_w8a8_release.py
```

- [仓库检查](check_navigation_repository.py)按[迁移清单](../setup/reproduction/layout.sha256)、原交付清单、12 月归档和 W8A8 协议校验路径与字节，编译检查 Python 语法。
- [复现工具测试](../tests/check_navigation_reproduction_unit.py)覆盖文件冲突、输入校验和案例顺序。
- [公开结果复算](verify_w8a8_release.py)从有效请求重算时延分位数，核对 SR、SPL 与评测窗口峰值。原始日志中的模型输出和轨迹需要另行验证。

其余 `check_`、`audit_`、`verify_` 脚本可能需要特定服务、数据或 GPU，使用前请查[复现条件](../docs/navigation_reproduction.md#准备历史运行目录)。
