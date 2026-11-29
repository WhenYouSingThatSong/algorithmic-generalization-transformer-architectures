# BFS / DFS Looped Transformer

本分支只维护 BFS、DFS 的 2×2 正式实验代码。两项任务分别组织配置、模型、训练、评测、Recovery 和测试，共用 Transformer 实现。

| 任务 | 入口与使用说明 | 配置 | 训练入口 |
|---|---|---|---|
| BFS | [BFS README](bfs_2x2_v1/README.md) | [configs](bfs_2x2_v1/configs/) | [train.py](bfs_2x2_v1/scripts/train.py) |
| DFS | [DFS README](dfs_2x2_v1/README.md) | [configs](dfs_2x2_v1/configs/) | [train.py](dfs_2x2_v1/scripts/train.py) |

```text
bfs_2x2_v1/       BFS 的 core、models、configs、scripts、tests
dfs_2x2_v1/       DFS 的 core、models、configs、scripts、data、tests
Simtransformer/   两项任务使用的 TransformerEncoder 和工具
docs/            研究索引、整理范围、验证结果
```

## 四组含义

| 组别 | 状态反馈 | 训练污染 |
|---|---|---|
| A | Discrete | 无 |
| B | Discrete | 有 |
| C | Continuous | 无 |
| D | Continuous | 有 |

容量为 `2L256`、`4L384`，Seed 为 `42`、`1234`、`2025`。这里的 `self_correction` 是训练配置名，不代表已经证明主动错误检测。

## 环境与数据

建议 Linux、Python 3.10+。先安装适合机器的 PyTorch，再安装 `requirements.txt`。生成 DFS 的 CLRS 数据还需 `requirements-data.txt`。

```bash
python -m pip install -r requirements.txt
```

仓库包含源码和配置。运行正式训练前，需要按各任务 README 放置冻结数据；评测还需对应 checkpoint。数据加载会验证 SHA256 和元信息，不能把重新生成的不同数据冒充原正式数据。

## 从哪里开始

1. 按 [BFS](bfs_2x2_v1/README.md) 或 [DFS](dfs_2x2_v1/README.md) 核对数据与运行命令。
2. 阅读 [验证范围](docs/VALIDATION.md)，区分无需数据的检查与依赖冻结资产的完整测试。
3. 已有正式测试、Recovery、状态转移和机制研究见 [研究索引](docs/RESEARCH_INDEX.md)。

本次目录整理参考 `reproduction` 的共享组件与实验入口分离，以及 `well_ordered_experiments` 的每项实验独立说明。来源、删除范围和历史版本见 [整理记录](docs/CLEANUP.md)。
