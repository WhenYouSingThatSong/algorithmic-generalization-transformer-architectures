# 精简分支验证

2026-11-30 在服务器独立目录 `/data/cuiyuehan/cyh_clean_validation_20261130/` 验证，使用既有 `clrs-new` Python 环境、CPU和空的 `CUDA_VISIBLE_DEVICES`。没有修改服务器训练目录或恢复暂停任务。

| 检查 | 结果 |
|---|---|
| 全部75个Python文件语法检查 | 通过 |
| BFS基础测试 `python tests/run_all.py --basic` | 7通过、0失败 |
| DFS基础测试 `python tests/run_all.py --basic` | 13通过、0失败 |
| 两任务的 `train.py`、`evaluate.py`、`recovery_eval.py`、`make_recovery_plan.py --help` | 8个入口均通过 |
| 保留的正式实现、配置、数据工具及共享Transformer | 68个文件与整理前源码逐字节相同 |

基础测试复用了已有测试函数，包括2×2配置约束、跨容量/组别参数清单、语义合法性与反例、DFS穷举小图检查、GPU阶段保护及输出路径保护。`--basic` 的选择表写在各自 `tests/run_all.py` 中。

未执行正式训练、完整冻结数据评测或历史权重等价复测。完整测试需要两份任务说明中的冻结数据、元信息、smoke数据及可选CLRS依赖；基础检查通过不代表训练结果已经复现。

测试运行器会把实际结果写到各任务的 `reports/test_results_partial.json` 或 `test_results.json`。这些输出属于运行结果，不跟踪进源码。
