# 正式评测前审计

审计通过后才开始测试集推理。没有重新训练，没有改 checkpoint、训练配置、测试标签或 Phase 1–6 的文件。分析代码在 `bfs_2x2_v1/analysis/formal_test_v1/`，结果只写在本目录。

## 24 个正式模型

24 个目录与矩阵一致，没有多余目录，没有 `FAILED`。每个 `DONE` 都是 `100 epochs, 156300 updates`。checkpoint 里的 `epoch=100`、`global_step=156300`，最后一轮 `train_loss` 都是有限数。组、容量、seed、`stage=formal`、`train_limit=null` 与目录名一致。共享合同哈希是 `58df03cf26d1fc00232d935cadf021b80118ff8caf73db553fb0c32f9810cd34`。学习率 1e-3，无梯度裁剪，无学习率调度，自由递归，评测循环数为 12。

checkpoint 内的 config 与 `config.json` 只差测试规模的键类型：内存里是整数 32/64/128，JSON 里是字符串。数据集路径和哈希相同。当前生产源文件的 SHA256 与训练时写进 config 的 `source_sha256` 一致，评测用的是训练时的模型代码。每个 `last.pt` 的 SHA256 在 `audit_runs.json`。

没有使用 precheck、smoke 或 `bfs_phase2_v1` / `bfs_paper_aligned_v1` 的权重。

## 数据

| 划分 | SHA256 | 图数 | n |
|---|---|---:|---:|
| train | `e23a2684…f5459776` | 50000 | 32 |
| val | `502c9ca6…a88f344f` | 1000 | 128 |
| test 32 | `31567517…31268249e` | 1024 | 32 |
| test 64 | `01b8d0eb…ae28a11b5` | 1024 | 64 |
| test 128 | `2ed8aa87…69be3b46d6` | 1024 | 128 |

三个测试集的 `final_reach` 与独立队列 BFS 的可达性逐节点一致。n=32 有 3 个不可达节点，n=64 和 n=128 为 0。训练图出度均值 8.75、最大 22；测试 n=32 均值 8.74、最大 19；n=64 均值 16.72、最大 34；n=128 均值 32.76、最大 57。

## 指标口径

`core/semantics.py` 的距离和局部合法性与 `reports/bfs_phase5/evaluate_phase5.py` 一致：`adj[u,v]` 表示 u→v，距离不用预测 parent。可达非源节点要求有边且 `d(parent)+1=d(v)`；源点和不可达节点要求 self pointer。Semantic FS 是逐图 `all(节点合法且 reach 与可达性一致)`，不是由节点准确率推出来的。

本目录里的 `semantic_parent_validity` 是全部节点上的合法率。Phase 5 里同名的 Semantic Parent 等于这里的 `reachable_non_source_parent_validity`，只在可达非源节点上计算。两列都保留。

Chain 的算法与 Phase 5 相同：从预测 parent 出发，N 步内走到距离为 0 的节点。`chain_fs` 另外要求每个节点的 reach 也正确。

Loop 0 是初始状态（self parent，reach 等于 source）。Loop 1 是第一次模型更新之后。Loop 4 是正式预算，Loop 12 是诊断。训练时的验证用了 oracle depth（`uses_oracle_depth=true`），那一列不进入本报告的测试表。

## 资源

轨迹评测使用当时空闲的 1 号和 7 号卡，每进程显存上限先是 25%、recovery 时改为 15%，没有结束其他进程。n=32/64/128 各 1024 张图全部评测。
