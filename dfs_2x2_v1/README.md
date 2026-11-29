# DFS 2×2

## 代码入口

| 目录/入口 | 用途 |
|---|---|
| `configs/` | 正式协议、容量及四组配置；`model_config.yaml` 等还供参考模型测试使用 |
| `core/` | 正式模型构造、loss、rollout、评测、语义、Recovery |
| `models/` | DFS 状态与模型实现，含参考测试所用实现 |
| `data/` | CLRS 提取、DFS 参考算法、语义校验、数据生成 |
| `scripts/train.py` | 正式训练和 epoch 边界续训 |
| `scripts/evaluate.py` | 节点/整图语义、完整状态及额外循环评测 |
| `scripts/recovery_eval.py` | 注入污染后的恢复评测 |
| `tests/` | 配置、状态转移、反馈、梯度、污染、恢复、语义及参考实现对照 |

DFS 正式配置继承 BFS 的共享训练设置，因此仓库中的 `bfs_2x2_v1/configs/` 是必要依赖。当前配置使用梯度裁剪1.0、`bptt_window: 8`，每图展开 `3n−1` 步；不能把源码中历史“full BPTT”描述当作当前配置。

## 数据

正式冻结文件及各自的同名 `.json` 元信息放在 `dfs_2x2_v1/data/dfs_data/`：`train_n32.npz`、`val_n128.npz`、`test_n32.npz`、`test_n64.npz`、`test_n128.npz`。SHA256、图数和 Seed 见 `configs/train_base.yaml`。部分模型测试另需 `runs/smoke_data/smoke_n32.npz` 及 CLRS 环境。

数据构建入口：

```bash
python data/build_dfs_dataset.py --help
```

重新生成数据会记录 CLRS 版本与校验值；只有与配置中的哈希一致才可用于复现既有正式结果。不要通过重写配置绕过数据身份检查。

## 运行

以下命令在 `dfs_2x2_v1/` 内运行。

```bash
cd dfs_2x2_v1
python scripts/train.py --help

# 无需冻结数据的合同、参数清单、语义和阶段保护检查。
python tests/run_all.py --basic

# 完整测试另需冻结数据、smoke数据、CLRS和配置差异报告。
# 放置完全匹配的数据与元信息后，可生成该报告；配置不匹配会拒绝写入。
python scripts/derive_config.py
python tests/run_all.py

python scripts/train.py --stage smoke --device cpu --capacity 2L256 --group A --seed 42 --train-limit 2 --val-limit 2 --epochs 1 --out smoke/2L256_A_seed42
DFS2X2_GPU_APPROVAL=formal python scripts/train.py --stage formal --device cuda --capacity 2L256 --group A --seed 42 --out runs/2L256_A_seed42
python scripts/evaluate.py --checkpoint runs/2L256_A_seed42/last.pt --stage formal --device cpu --sizes 32,64,128 --out runs/2L256_A_seed42/evaluation_new.json
python scripts/recovery_eval.py --help
```

`DFS2X2_GPU_APPROVAL` 是代码中的阶段开关，不会选择空闲 GPU。BFS/DFS 的同名 `core` 模块需在各自独立的 Python 进程中运行。

## 输出与续训

`runs/<配置>/` 保存模型、优化器、随机数状态、进度、训练日志及 `DONE`。`last.pt` 在 epoch 边界原子保存；重复原命令可续训。没有即时 checkpoint 信号处理器，`SIGSTOP` 只暂停进程，既不保存当前轮也不释放显存。

截至2026-11-30，服务器当前四个 DFS seed42 任务与队列按用户要求暂停。此代码整理不恢复它们。已验证的落盘保存点：A/C为epoch23、step35949；B/D为epoch19、step29697。它们不是已完成的正式实验结果。

运行正式任务前请自行核对资源。此分支移除了绑定个人服务器和GPU的自动队列脚本。
