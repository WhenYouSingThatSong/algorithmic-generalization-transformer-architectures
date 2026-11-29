# BFS 2×2

## 代码入口

| 目录/入口 | 用途 |
|---|---|
| `configs/` | 固定训练协议、两种容量、四组因素 |
| `models/` | 模型、反馈、训练 rollout、污染 |
| `core/` | 配置合同、冻结数据、语义验证、评测与 Recovery |
| `scripts/train.py` | 单个配置训练与 epoch 边界续训 |
| `scripts/evaluate.py` | 保存逐轮测试指标和预测轨迹 |
| `scripts/make_recovery_plan.py`、`recovery_eval.py` | 配对污染计划及恢复评测 |
| `tests/` | 配置、语义、梯度、污染、恢复与运行保护检查 |

## 数据

从仓库根目录读取 `runs/bfs_paper_aligned_data/` 下的 `train_n32.pt`、`val_n128.pt` 和 `test_n32.pt`、`test_n64.pt`、`test_n128.pt`。文件 SHA256、图数和 Seed 均在 `configs/train_base.yaml`。

此精简分支使用既有冻结数据，不携带旧版 BFS 训练器。没有数据时，`--help` 和无需数据的代码检查可以执行，但正式训练和完整测试不能执行。

## 运行

以下命令在 `bfs_2x2_v1/` 内运行。正式训练需要空闲 GPU；`BFS2X2_GPU_APPROVAL` 是代码要求的阶段开关，不会自动预约 GPU。

```bash
cd bfs_2x2_v1
python scripts/train.py --help
python tests/run_all.py --basic
# 完整测试需要冻结数据。
python tests/run_all.py

# 先用独立 smoke 目录做 CPU 小试，需已经放置冻结数据。
python scripts/train.py --stage smoke --device cpu --capacity 2L256 --group A --seed 42 --train-limit 32 --val-limit 8 --epochs 1 --out smoke/2L256_A_seed42

# 正式预算由配置锁定。
BFS2X2_GPU_APPROVAL=formal python scripts/train.py --stage formal --device cuda --capacity 2L256 --group A --seed 42 --out runs/2L256_A_seed42

# 普通逐轮评测及 Recovery 是不同实验。
python scripts/evaluate.py --run runs/2L256_A_seed42 --stage formal --device cpu --sizes 32 64 128 --loops 12
python scripts/recovery_eval.py --help
python scripts/make_recovery_plan.py --help
```

更改 `--group`、`--capacity` 和 `--seed` 运行其余配置。完整矩阵是24个模型，不能将单个 Seed 的结果替代三 Seed 比较。

## 输出与续训

`runs/<配置>/` 保存 `config.json`、`metrics.jsonl`、`last.pt`、`best.pt` 和 `DONE`。正式选模规则为 `last_epoch`；`best.pt` 仅作为辅助。

重复同一训练命令会读取同目录 `last.pt` 并检查配置。恢复点是已保存的 epoch 边界；当前实现不支持在任意训练步收到暂停信号就自动保存。评测在运行目录的 `eval/` 写入结果，已经存在的指标文件会拒绝覆盖。

历史结果与机制代码入口集中在 [研究索引](../docs/RESEARCH_INDEX.md)。
