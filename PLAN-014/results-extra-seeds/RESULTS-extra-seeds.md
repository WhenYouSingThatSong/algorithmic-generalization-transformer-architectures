# PLAN-014 · 用户授权扩种（5 个新种子 × 7 份权重）

- 背景：`FOLLOWUP.md` 的冻结任务边界为 42/1234；本轮由**用户明确授权**扩种，配方与冻结协议完全相同（同宽缓存、同超参、同数据）。
- 种子：**2025、2026、7、7777、2024**（后三个为用户“随便其他三个”的取值）。
- 每组 7 份：干净 A-cls / C0-cls / C-cls / A-reg / C-reg（1,563 步退火 + best_id 选模），TF-only A-cls / C-cls（6,250 步全教师、无选模）。
- 执行：`PLAN-014/stage1_extra_dispatch.py`（提交 `fec7557`/`682c77e`），一卡一作业、最多 3 卡、占卡不撒手；00:24:52 启动、01:50:58 结束（**约 1.5 小时**，35 个作业）。

## 核验

- **35/35 通过**：每组 `last.pt` 均 `epoch=10`、`scheduler.last_epoch=6250`、`model`+AdamW 状态齐全；TF-only 另查 `tf_only=true` 与 6,250 条 `steps.jsonl`；每组 `val-diagnostics/` 均存在。
- 干净组用 `best_id.pt` 诊断、TF-only 用 `last.pt`；`node_rounds` 均为 113,300。

## 逐组 val_id（TF 精确 / 自由运行精确，分母 113,300）


### seed 2025

| 类型 | 组 | TF_exact | free_exact |
|---|---|---:|---:|
| clean | A-cls | 0.999921 | 0.999850 |
| clean | C0-cls | 0.998897 | 0.997908 |
| clean | C-cls | 0.999991 | 1.000000 |
| clean | A-reg | 0.995799 | 0.993857 |
| clean | C-reg | 0.996452 | 0.997838 |
| tf | A-cls | 0.999982 | 0.999903 |
| tf | C-cls | 1.000000 | 1.000000 |

### seed 2026

| 类型 | 组 | TF_exact | free_exact |
|---|---|---:|---:|
| clean | A-cls | 0.999965 | 0.999929 |
| clean | C0-cls | 0.999947 | 0.999903 |
| clean | C-cls | 0.999991 | 0.999991 |
| clean | A-reg | 0.994272 | 0.992118 |
| clean | C-reg | 0.975499 | 0.987449 |
| tf | A-cls | 0.999965 | 0.999956 |
| tf | C-cls | 1.000000 | 1.000000 |

### seed 7

| 类型 | 组 | TF_exact | free_exact |
|---|---|---:|---:|
| clean | A-cls | 0.999982 | 0.999982 |
| clean | C0-cls | 0.999912 | 0.999868 |
| clean | C-cls | 1.000000 | 1.000000 |
| clean | A-reg | 0.994872 | 0.992745 |
| clean | C-reg | 0.988270 | 0.993742 |
| tf | A-cls | 0.999974 | 0.999876 |
| tf | C-cls | 1.000000 | 1.000000 |

### seed 7777

| 类型 | 组 | TF_exact | free_exact |
|---|---|---:|---:|
| clean | A-cls | 0.999956 | 0.999885 |
| clean | C0-cls | 0.999515 | 0.999223 |
| clean | C-cls | 1.000000 | 1.000000 |
| clean | A-reg | 0.994810 | 0.992868 |
| clean | C-reg | 0.992851 | 0.995172 |
| tf | A-cls | 0.999982 | 0.999956 |
| tf | C-cls | 1.000000 | 1.000000 |

### seed 2024

| 类型 | 组 | TF_exact | free_exact |
|---|---|---:|---:|
| clean | A-cls | 0.999153 | 0.998447 |
| clean | C0-cls | 0.999823 | 0.999753 |
| clean | C-cls | 1.000000 | 1.000000 |
| clean | A-reg | 0.996143 | 0.994166 |
| clean | C-reg | 0.976011 | 0.986805 |
| tf | A-cls | 0.999991 | 0.999965 |
| tf | C-cls | 0.999991 | 0.999991 |

## 产物

- `extra-seeds-summary.csv`（35 行）
- 逐组诊断：`tmp/plan014-wide-full/<cell>/seed-<seed>/val-diagnostics/`、`tmp/plan014-extra-tf/<cell>/seed-<seed>/val-diagnostics/`
- 权重：`last.pt` / `best_id.pt`（TF-only 无 best_id）留存服务器原路径

