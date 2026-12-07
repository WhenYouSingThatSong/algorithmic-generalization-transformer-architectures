# BFS 2×2 既有产物审计（只查已有文件，未训练、未重跑评测）

- 审计对象：`bfs_2x2_v1`（代码参照提交 `9741242`，历史报告位于 `b177d6e`，分支 `cyh-new-task-code`）
- 审计输入：git 中该分支已跟踪的文件 + 本机可用目录
- 审计日期：2026-12-07

## 0. 结论

1. **24 个正式 run 的原始产物（`metrics.jsonl`、`last.pt`、`raw/` 评测、`reports/*.json`、`PER_SEED_SUMMARY.csv`）在仓库与本次可访问的本机目录里都不存在。**
   - 该分支 `.gitignore` 排除 `**/runs/`、`*.jsonl`、`*.pt`、`**/reports/*.json`、`**/raw/`；
   - 本机暂停包 `DFS_OFFLINE_BUNDLE_20261202.tar.gz` 内含 46 个 BFS 条目，**全部是源码与配置**，无 run；
   - `_publication/SERVER_SOURCE_MANIFEST.json`（2026-11-28，634 个文件）中 `bfs_2x2_v1` 有 131 条，**无一条位于 `/runs/` 下**。
2. **逐 epoch 的训练/验证曲线无法导出**。可复核的只有 git 中的 8 份 markdown 报告，其中 `TEST_EVALUATION_REPORT.md` 给出 Loop 4 的 24 行均值表（每个 n 8 行）。
3. 因此"普通连续模型 C 随容量变大掉分、D 变化方向相反，能否从原训练过程看出原因"——**用现有文件回答不了**；缺的正是 24 份 `metrics.jsonl`（及其派生 `training_dynamics.json`）。

## 1. 24 个 run 的登记

矩阵 = 2 容量 × 4 组 × 3 种子（`configs/train_base.yaml: seeds [42, 1234, 2025]`）。

| 组 | latent | self_correction |
| --- | --- | --- |
| A | discrete | false |
| B | discrete | true |
| C | continuous | false |
| D | continuous | true |

| 容量 | 层数 | hidden | 头数 | 位置编码 | dropout |
| --- | --- | --- | --- | --- | --- |
| 2L256 | 2 | 256 | 16 | DeBERTa | 0.1 |
| 4L384 | 4 | 384 | 16 | DeBERTa | 0.1 |

训练（`train_base.yaml`）：AdamW lr 1e-3、`scheduler: none`、`gradient_clip: none`、batch 32、100 epoch × 1563 = 156,300 updates、`rollout.mode: free_running`、`selection: last_epoch`。

逐 run 的预期路径与产物存在性见 `bfs-runs.csv`（24 行）：预期目录
`/nfs-data/sdd/cuiyuehan/loop_self_correction/algorithmic-generalization-transformer-architectures/bfs_2x2_v1/runs/<capacity>_<group>_seed<seed>`
（命名取自 `REPRODUCE.md` 示例 `--run runs/2L256_A_seed42`）；**24 行的 `metrics_jsonl_present` 与 `last_pt_present` 均为 `no`**。

`AUDIT_REPORT.md` 称 24 个目录齐备、每个 `DONE` 为 `100 epochs, 156300 updates`、`last.pt` 的 SHA256 记在 `audit_runs.json`；**该 JSON 未被跟踪**（`**/reports/*.json`），无法核对。

## 2. 能拿到的表

| 表 | 内容 | 位置 |
| --- | --- | --- |
| `bfs-eight-rows.csv` | Loop 4、每个 n 的 8 行（2 容量 × A/B/C/D），Exact FS / Semantic FS / 可达非源 parent 合法率的 3 种子均值与样本标准差 | 转录自 `TEST_EVALUATION_REPORT.md §Loop 4 主结果` |
| `bfs-per-seed-quoted.csv` | 报告正文引用的逐种子数值（16 组），标明出处 | `FACTORIAL_ANALYSIS.md`、`FINAL_RESEARCH_REPORT.md`、`GENERALIZATION_ANALYSIS.md`、`TEST_EVALUATION_REPORT.md` |
| `bfs-runs.csv` | 24 个 run 的配置、预期路径、产物存在性 | 本审计 |

**逐种子完整分数的载体 `PER_SEED_SUMMARY.csv` 不在 git**（`.` 该分支没有跟踪任何 csv），只能取正文引用到的那些。

## 3. 协议事实（`train_base.yaml` + `AUDIT_REPORT.md`）

| 划分 | 图数 | n | 种子 |
| --- | --- | --- | --- |
| 训练 | 50,000 | 32 | 710003 |
| 验证 | 1,000 | 128 | 810003 |
| 测试 32 / 64 / 128 | 各 1,024 | 32 / 64 / 128 | 910003 |

- 验证与测试**不是同一题流**（810003 对 910003）；三个测试集共用 910003、规模不同。
- **验证轮数按图定**：`validation.loops: max_valid_transitions_plus_1`（配合 `uses_oracle_depth`）。
- **正式测试轮数固定**：`evaluation.loops: 12`，主比较用 Loop 4。
- 所以"训练期验证"与"正式测试"的轮数口径不同，两者数值不可直接对比；看板要求的"固定轮数 / 按样本定轮数分列"，在这份协议里分别是 正式测试（固定）与 训练期验证（按图）。
- `AUDIT_REPORT.md` 另记：训练图出度均值 8.75 / 最大 22；测试 n=32 为 8.74 / 19；n=64 为 16.72 / 34；n=128 为 32.76 / 57。

## 4. 八行均值的追溯

- 位置：`bfs_2x2_v1/reports/formal_test_v1/TEST_EVALUATION_REPORT.md` §Loop 4 主结果（提交 `b177d6e`）。
- 行：每个 n 8 行 = {2L256, 4L384} × {A, B, C, D}。
- 每行口径：**每模型 1,024 张测试图、3 个训练种子、Loop 4、取最后一轮权重**。
- 均值：3 个 seed 的算术平均；`±` 为样本标准差（除以 2），不是置信区间。
- 逐种子：引自 `PER_SEED_SUMMARY.csv`，该文件**不在库**；正文另有逐种子数字，已抄入 `bfs-per-seed-quoted.csv`。

## 5. 缺失清单

| 应有产物 | 份数 | 状态 | 原因 |
| --- | --- | --- | --- |
| `runs/<cap>_<group>_seed<seed>/metrics.jsonl` | 24 | 缺失 | 分支 `.gitignore`: `**/runs/`、`*.jsonl`；本机无此目录 |
| `runs/*/last.pt` | 24 | 缺失 | `*.pt` 被忽略；本机无 |
| `reports/formal_test_v1/training_dynamics.json` | 1 | 缺失 | `**/reports/*.json` 被忽略 |
| `reports/formal_test_v1/PER_SEED_SUMMARY.csv` | 1 | 缺失 | 未被跟踪（分支无任何 csv） |
| `reports/formal_test_v1/raw/` | 24 目录 | 缺失 | `**/raw/` 被忽略 |
| `reports/config_audit.json`、`test_results.json`、`smoke_results.json` | 3 | 缺失 | `**/reports/*.json` |
| `audit_runs.json`（24 份 `last.pt` 的 SHA256） | 1 | 缺失 | `**/reports/*.json` |

**若曲线要补，需要的字段**（来自 `analysis/formal_test_v1/training_dynamics.py`）：

- step 级：`grad_norm`、`loss`、`epoch`、`global_step`、`masked_nodes`
- epoch 级：`train_loss`、`train_pointer_ce`、`train_reach_bce`、`validation.{loss, exact_fs, semantic_fs, loops, uses_oracle_depth}`、`parameter_norm`、`gpu_max_memory_allocated`、`gpu_max_memory_reserved`、`seconds`、`global_step`、`gradient_norm_max`

这些字段说明原训练**确实记录过**逐 epoch 的训练损失与验证 Exact/Semantic FS（以及 `validation_uses_oracle_depth`），只是文件不在库内。

## 6. 三类问题现在能区分到什么程度

| 问题 | 能否回答 | 依据 / 缺口 |
| --- | --- | --- |
| 训练拟合（是否学会训练集） | 部分 | 报告称在训练集 256 张图上，失败 seed 与成功 seed 的 Exact FS 都是 1；**逐 epoch 训练损失曲线缺** |
| 同规模泛化（n=32 留出） | 能 | `bfs-eight-rows.csv` 的 n=32 行；测试题流与训练/验证不同种子 |
| 跨规模泛化（n=64 / n=128） | 能 | 同表 n=64 / n=128 行 |
| 训练过程（损失/梯度/验证随 epoch） | **不能** | 缺 24 × `metrics.jsonl`；`training_dynamics.json` 被忽略 |
| 逐种子完整分数 | 部分 | 缺 `PER_SEED_SUMMARY.csv`；只有正文引用 |

## 7. 报告中与训练过程有关的既有陈述（转述，未复核）

以下均为报告作者的陈述，原始日志缺失，本审计**无法复核**：

- `GENERALIZATION_ANALYSIS.md`：2L256 C seed 42 整个训练中 `grad_norm > 50` 只有 4 步（epoch 2、8、9、100），四次的 `masked_nodes` 都为 0；最大一次在 epoch 100、global step 155962、`grad_norm` 176.06、该步 loss 0.580；前一 epoch 训练 loss 0.00021、梯度最大 0.019、参数范数 200.2，最后 epoch 训练 loss 0.00829、参数范数 209.9。
- 同文：4L384 C seed 2025 在 epoch 18 出现 `grad_norm` 445；学习率全程 1e-3、无裁剪、无衰减。
- 同文：四组最后一轮训练 loss 在 1e-4–1e-3（上述 0.008 除外）；验证 loss 用 n=128 与 oracle depth，与固定 4/12 轮测试不是同一个数。
- 同文：训练 loss 接近 0 不表示测试 Semantic FS 高。

## 8. 原始路径索引

- 服务器根：`/nfs-data/sdd/cuiyuehan/loop_self_correction/algorithmic-generalization-transformer-architectures`（`_publication/SERVER_SOURCE_MANIFEST.json`，2026-11-28T05:33Z，634 文件，含 `bfs_2x2_v1` 131 条，**无 `/runs/` 条目**）
- run 目录命名：`bfs_2x2_v1/runs/<capacity>_<group>_seed<seed>`（`REPRODUCE.md`）
- 历史报告提交：`b177d6e`；报告文件：`bfs_2x2_v1/reports/formal_test_v1/{TEST_EVALUATION_REPORT,FACTORIAL_ANALYSIS,GENERALIZATION_ANALYSIS,FINAL_RESEARCH_REPORT,CROSS_PHASE_COMPARISON,RECOVERY_ANALYSIS,AUDIT_REPORT,REPRODUCE}.md`
- 本机 cyh 目录：`/workspace/lab-xj/users/jinxi/code/cyh/algorithmic-self-correction/`（6.0 GB，其中 `.venv` 5.7 GB、`dfs_2x2_v1` 282 MB；**BFS 仅有源码/配置**）
- 本机暂停包：`/workspace/lab-xj/users/jinxi/code/cyh/DFS_OFFLINE_BUNDLE_20261202.tar.gz`（DFS 专用；BFS 46 条全是源码）

## 9. 边界

本审计只登记已有文件、转录报告数字、列出缺失项；**不对"C 掉分、D 反向"给机制解释**。按看板要求，若现有数据不够区分，已写明缺哪一项（24 份 `metrics.jsonl` 与 `PER_SEED_SUMMARY.csv`）。