# 当前 BFS 实验：从这里开始

服务器项目：`/nfs-data/sdd/cuiyuehan/loop_self_correction/new`。

## 当前入口

| 文件（服务器 experiments/ 下） | 用途 |
|---|---|
| clrs_bfs_aligned.py | 对齐可迁移论文配置的 BFS 模型、训练与评测 |
| run_bfs_aligned.py | A/B/C × 42/1234/2025 队列；不要重复启动 |
| status_bfs_aligned.py | 只读查询训练进度 |
| test_bfs_aligned.py | 配置、数据遍历、梯度和跨规模检查 |

完整协议见 `BFS_PAPER_ALIGNED_PROTOCOL.md`。

## 必须保留的依赖

`clrs_bfs_aligned.py → clrs_bfs_v2.py → clrs_bfs_scale.py → clrs_bfs_recursive_train.py`

以上旧命名模块仍被当前训练使用，不可直接删除。原始 `Simtransformer/`、
`experiments/model.py`、tokenizers、配置及论文仓库文件保留。
正在运行期间不重构导入关系，以免不同 seed 使用不同实现。

## 当前数据与结果

- `runs/bfs_paper_aligned_data/`：当前固定训练/验证/测试数据。
- `runs/bfs_paper_aligned_v1/`：当前队列、日志、checkpoint 与评测汇总。
- `experiments/configs/strict_unlocking_A/`、`strict_unlocking_B/`：模型配置来源。
- `runs/strict_unlocking_preparation/`：论文参数核查记录。

## 2026-11-23 清理记录

按用户要求永久删除旧归档 `archive/cleanup_20261122/`、旧 n8/n16 BFS 实验、
根目录 checkpoints 下旧版 clrs_*.pt、deep_v2 结果与旧诊断入口。
服务器未完成的 Phase3 v1 输出也已删除。具体见 `reports/cleanup_20261123/`。

保留正式 deep_v3、Phase3 v2、Phase5/6 报告与复核输入、Insertion Sort 实验。
Phase6 raw 首轮记录仍被复跑脚本用作一致性检查，不能当作无用副本删除。
Phase2 队列及其数据保留：清理检查时 D seed2025 正在运行。
当前九个正式 checkpoint 和三个固定测试集清理前后 SHA256 相同。
