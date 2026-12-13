# PLAN-014 · E10 冻结长展开（阶段一：历史闸门与短分支）

- 执行提交：`5680951`；执行检出 `tmp/analysis/frozen-long`（HEAD 固定，未在其内改源码）。
- 输出根 `tmp/plan014-frozen-long-v1`；日志 `tmp/plan014-frozen-long-v1-logs`；GPU 3（单卡，只读推理）。
- 环境：PyTorch 2.6.0+cu124、float32、matmul high、batch 32、OMP_NUM_THREADS=2。

## 已完成

| 步骤 | 结果 |
|---|---|
| 专项测试 | `test_frozen_long*` **10 项全过**（8.1 s） |
| 权重核验 | `check` **PASS**：35 份 E10 权重身份、3 份 payload、参考文件全部一致 |
| pilot（C-42 · depth20 · 32 图） | **13.7 s**，峰值显存 0.30 GB，单单元输出 4.9 MB |
| **H+50 历史复现** | **105/105 单元 PASS，FAIL 0**；逐单元回核 18 项整数 |

## 复现覆盖

| 臂 | 划分 | 单元数 | 回核整数合计 |
|---|---|---:|---:|
| A | depth20 | 7 | 19656 |
| A | sparse | 7 | 12726 |
| A | test_id | 7 | 12096 |
| C | depth20 | 7 | 19656 |
| C | sparse | 7 | 12726 |
| C | test_id | 7 | 12096 |
| C0 | depth20 | 7 | 19656 |
| C0 | sparse | 7 | 12726 |
| C0 | test_id | 7 | 12096 |
| D | depth20 | 7 | 19656 |
| D | sparse | 7 | 12726 |
| D | test_id | 7 | 12096 |
| TF-C | depth20 | 7 | 19656 |
| TF-C | sparse | 7 | 12726 |
| TF-C | test_id | 7 | 12096 |

合计：**105 个单元**、**222390 项整数回核**，无差异。

## 资源与预算（pilot 实测外推）

- 105 单元在 pilot 速率下粗估 **≈6.4 小时**（程序内 `seconds_at_pilot_rate` = 23,060 s），输出 ≈8.2 GB；未校准 CPU/回放/打包开销。
- 正式 H+500 尚未执行：`report` 需要 `cases/done.json`（H+500 阶段产物），因此本交付只覆盖**闸门 + 短分支**，已在看板标注。

## 未做（按用户决定挂起）

- `run`（FR/TF 每图展开至 H+500、三起点干预、短分支、信号与逐层注意力核验）未启动；
- 因此 `report` 无法生成完整 REPORT.md；本文件的计数来自 `replay/` 的 105 份 `replay.csv` 与 `done.json`。

## 文件

- `replay/<臂>-<种子>-<划分>/`：105 份 `replay.csv`（18 项整数逐轮计数）与 `done.json`；
- `pilot/`：C-42 depth20 试跑产物；
- `spec.json`：协议、提交、代码哈希、缓存与 payload 固定值；
- `*-index.csv`：三个测试划分的图索引；
- `logs/`：tests、check、pilot、replay、report 日志与 `revision.txt`；
- `manifest.json`：本目录全部文件的 SHA-256。

