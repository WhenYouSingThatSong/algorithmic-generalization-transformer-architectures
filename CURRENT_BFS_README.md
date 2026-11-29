# 当前 BFS 实验：从这里开始

服务器项目：`/nfs-data/sdd/cuiyuehan/loop_self_correction/new`。

论文原代码留在 `experiments/` 和 `Simtransformer/`。在此之上单独加的 BFS 任务代码都在 `bfs/`。

## 论文原代码（不要和 BFS 混放）

`experiments/` 里的 `train.py`、`model.py`、`tokenizers.py`、`dag_generator.py`、`generate_data.py`、`baselines/`、`evaluation/`、`model_interp/`、`example_configs/`，以及 `Simtransformer/`。BFS 只调用其中未改过的 `TransformerEncoder` 和 `EasyDict`。

## 自己加的 BFS 代码

依赖从下到上：

| 文件 | 作用 |
|---|---|
| `bfs/clrs_bfs_recursive_train.py` | 最早的 CLRS-BFS 适配。`cfg()` 给编码器提供论文同款超参（NoPE、非因果注意力）。后面的 BFS 模型都用这个 `cfg`。 |
| `bfs/clrs_bfs_scale.py` | 图规模无关的指针/可达头、CLRS batch 解包、A/B/C 三种状态。 |
| `bfs/clrs_bfs_v2.py` | 在 scale 上加教师转移、离散/连续噪声和隐藏状态。C 使用连续隐状态。 |
| `bfs/clrs_bfs_aligned.py` | 当前正式训练。用 `bfs/configs/strict_unlocking_A` 或 `_B` 的论文宽度，关掉因果注意力。组 A/B/C。 |
| `bfs/clrs_bfs_phase2_v2.py` | v2 的 Phase2 分支。D 与 C 一样走连续隐状态；AL 走离散状态。 |
| `bfs/clrs_bfs_phase2.py` | Phase2 训练入口。组 AL/D，外加 `--smoke`。AL 用 B 的宽度，其余用 A 的宽度。 |

入口：

| 文件 | 用途 |
|---|---|
| `bfs/run_bfs_aligned.py` | A/B/C × 42/1234/2025 队列。九个 run 已完成，不要重复启动。 |
| `bfs/status_bfs_aligned.py` | 只读查询 aligned 进度。 |
| `bfs/test_bfs_aligned.py` | 配置、数据遍历、梯度和跨规模检查。 |
| `bfs/run_phase2_queue.py` | 等 aligned 结束后跑 AL/D。六个 run 已完成。 |
| `bfs/run_abc_parallel.py` | 当时用来接上已有 B 任务的并行调度，正式入口是 `run_bfs_aligned.py`。 |
| `bfs/audit_bfs_depth.py` | 只读核对已存 BFS 数据的最短路深度。 |

`bfs/configs/strict_unlocking_A/`、`strict_unlocking_B/` 是从论文配置取出的模型宽度，不是论文 DAG 数据配置。

完整协议见 `BFS_PAPER_ALIGNED_PROTOCOL.md`。Insertion Sort 已独立到 `insertion_sort/`（代码、`runs/`、`reports/` 都在里面），自带 `encoder_config.py`，不再依赖 `bfs/`。

## 当前数据与结果

- `runs/bfs_paper_aligned_data/`：固定训练/验证/测试数据。
- `runs/bfs_paper_aligned_v1/`：aligned 队列、日志、checkpoint 与评测。
- `runs/bfs_phase2_v1/`：AL/D 的 Phase2 结果。
- `runs/strict_unlocking_preparation/`：论文参数核查记录。

## 2026-11-24 整理

BFS 脚本和 `configs/` 从 `experiments/` 移到 `bfs/`。训练、评测里的导入路径已一起改掉。已完成结果 JSON 里的旧路径保持原样，那是当时的哈希记录。

Insertion Sort 从 `experiments/`、`runs/insertion_sort_v1/`、`reports/insertion_sort_*` 整体移到 `insertion_sort/`，`cfg()` 复制为 `insertion_sort/encoder_config.py`（内容与 BFS 那份相同）。

## 2026-11-23 清理记录

按用户要求永久删除旧归档 `archive/cleanup_20261122/`、旧 n8/n16 BFS 实验、
根目录 checkpoints 下旧版 clrs_*.pt、deep_v2 结果与旧诊断入口。
服务器未完成的 Phase3 v1 输出也已删除。具体见 `reports/cleanup_20261123/`。

保留正式 deep_v3、Phase3 v2、Phase5/6 报告与复核输入、Insertion Sort 实验。
Phase6 raw 首轮记录仍被复跑脚本用作一致性检查，不能当作无用副本删除。
Phase2 队列及其数据保留。
当前九个正式 checkpoint 和三个固定测试集清理前后 SHA256 相同。
