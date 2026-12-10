# PLAN-014 阶段 1 · 干净基线十组（种子 42、1234）

- 任务来源：`PLAN-014/stage1-smoke/wide-codebook/H100交接.md` 与看板 12:55/13:17/16:35 三条。
- 数据：本机生成宽缓存 `tmp/plan014-stage1-wide-cache`（24,500 图、500 对）；审计 `passed=true`、`K=144`，各 split 的图数与 `payload_sha256` 与参考 `PLAN-014/stage1-smoke/wide-codebook/cache-audit.json` 逐项相同。
- 训练：20,000 张训练图；每组 10 epoch × 625 步 = 6,250 次更新；batch 32；前 1,563 步线性退火；配方按交接单原样。
- 执行：`PLAN-014/stage1_dispatch.py`（提交 `8d68955`，占卡改法 `39b032e`）一卡一组、最多 3 卡、跑完立刻在同卡接下一组；十组全部完成，派发器退出。

## 1. 十份断点（均通过交接单的核验）

每组保留 `warmup.pt`、`best_id.pt`、第 10 epoch 的 `last.pt`。核验项：`epoch=10`、`seed` 与组别匹配、`model`/`optimizer.param_groups`/每个参数的 `exp_avg/exp_avg_sq/step` 齐全、`scheduler.last_epoch=6250`、`warmup.pt` 与 `best_id.pt` 存在。**十组全部 OK。**

| 组 | 种子 | `last.pt`（第 10 epoch） | `best_id.pt` | `val-diagnostics` |
|---|---|---|---|---|
| A-cls | 42 | `tmp/plan014-wide-full/A-cls/seed-42/last.pt` | 同目录 `best_id.pt` | 同目录 `val-diagnostics/` |
| A-cls | 1234 | `tmp/plan014-wide-full/A-cls/seed-1234/last.pt` | 同目录 `best_id.pt` | 同目录 `val-diagnostics/` |
| C0-cls | 42 | `tmp/plan014-wide-full/C0-cls/seed-42/last.pt` | 同目录 `best_id.pt` | 同目录 `val-diagnostics/` |
| C0-cls | 1234 | `tmp/plan014-wide-full/C0-cls/seed-1234/last.pt` | 同目录 `best_id.pt` | 同目录 `val-diagnostics/` |
| C-cls | 42 | `tmp/plan014-wide-full/C-cls/seed-42/last.pt` | 同目录 `best_id.pt` | 同目录 `val-diagnostics/` |
| C-cls | 1234 | `tmp/plan014-wide-full/C-cls/seed-1234/last.pt` | 同目录 `best_id.pt` | 同目录 `val-diagnostics/` |
| A-reg | 42 | `tmp/plan014-wide-full/A-reg/seed-42/last.pt` | 同目录 `best_id.pt` | 同目录 `val-diagnostics/` |
| A-reg | 1234 | `tmp/plan014-wide-full/A-reg/seed-1234/last.pt` | 同目录 `best_id.pt` | 同目录 `val-diagnostics/` |
| C-reg | 42 | `tmp/plan014-wide-full/C-reg/seed-42/last.pt` | 同目录 `best_id.pt` | 同目录 `val-diagnostics/` |
| C-reg | 1234 | `tmp/plan014-wide-full/C-reg/seed-1234/last.pt` | 同目录 `best_id.pt` | 同目录 `val-diagnostics/` |

逐组路径与 `best_id.pt` 的 SHA-256 见 `checkpoints.tsv`。

## 2. `val-summary.csv`（完整 1,000 张 `val_id`；113,300 个真值可达非源节点轮次，其中高底数桶 34,206）

| cell | seed | TF_exact | free_exact | TF_high_base | TF_pred_legal | val_shift_mae |
|---|---:|---:|---:|---:|---:|---:|
| A-cls | 42 | 0.999982 | 0.999956 | 1.000000 | 0.999991 | 0.0000441 |
| A-cls | 1234 | 0.999974 | 0.999921 | 1.000000 | 0.999974 | 0.0000353 |
| C0-cls | 42 | 0.999947 | 0.999912 | 0.999971 | 1.000000 | 0.0000441 |
| C0-cls | 1234 | 0.999894 | 0.999823 | 0.999766 | 0.999929 | 0.0000618 |
| C-cls | 42 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.0000088 |
| C-cls | 1234 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.0000177 |
| A-reg | 42 | 0.994122 | 0.991483 | 0.988131 | 1.000000 | 0.018182 |
| A-reg | 1234 | 0.995463 | 0.993522 | 0.990323 | 0.999991 | 0.011174 |
| C-reg | 42 | 0.997882 | 0.998544 | 0.996024 | 1.000000 | 0.011589 |
| C-reg | 1234 | 0.990247 | 0.994740 | 0.985617 | 1.000000 | 0.044810 |

`val-summary.csv` 由交接单给出的脚本生成，脚本对每组都校验了：完整 `val_id`（1,000/1,000）、`anchors=[0,100]`、`training.jsonl` 为 10 个 epoch × 625 步、`best_id.pt` 的 SHA-256 与 `metrics.json` 记录一致、最佳 epoch 与 `best_updated` 一致、G1 与平移的分母（113,300 / 34,206）与缓存审计一致。

## 3. 逐 epoch 的 ID 精确率（`training.jsonl`，每行 10 份已复制到 `training/`）

| run | e1 … e10 | Δ(e9→e10) | 最佳 epoch |
|---|---|---:|---:|
| A-cls-42 | .9997 .9999 .9994 .9998 .9998 .9998 .9999 .9999 .9999 .9999 | +0.000000 | 10 |
| A-cls-1234 | .9999 .3339 .9995 .9999 .9999 .9999 .9999 .9999 .9999 .9999 | +0.000000 | 8 |
| C0-cls-42 | 1.0000 .5923 .8931 .9997 1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 | +0.000000 | 9 |
| C0-cls-1234 | 1.0000 .5977 .9970 .9998 .9999 .9999 .9999 .9999 .9999 .9999 | +0.000000 | 1 |
| C-cls-42 | .9999 .8260 1.0000 .9865 1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 | +0.000000 | 10 |
| C-cls-1234 | 1.0000 .6935 1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 | +0.000000 | 10 |
| A-reg-42 | .0357 .2401 .3492 .2820 .5916 .7328 .9884 .9972 .9989 .9989 | +0.000000 | 10 |
| A-reg-1234 | .1720 .2980 .1918 .4342 .6518 .8421 .9731 .9981 .9990 .9990 | +0.000000 | 10 |
| C-reg-42 | .1484 .1682 .4077 .4196 .5381 .9986 .9995 .9997 .9997 .9998 | +0.000045 | 10 |
| C-reg-1234 | .0406 .0702 .3403 .6903 .8475 .9384 .9681 .9991 .9995 .9995 | −0.000045 | 9 |

只报数：e9→e10 的最大变化为 **+4.5e-5**（C-reg-42），其余 ≤ 1e-6；分类组在 e3–e5 后基本饱和，回归组在 e7–e8 之间还有较大上升（如 A-reg-42 的 .7328 → .9884）。是否有组仍受 10 epoch 预算限制，由研究者判断。

## 4. HOOK-6 触发条件（只列数值）

条件：两个种子的 `TF_high_base` 均 < 0.90，**或**两个种子的 `val_shift_mae` 均 > 1.0。

- A-cls：`TF_high_base` 1.0 / 1.0；`val_shift_mae` 4.4e-5 / 3.5e-5
- C0-cls：0.99997 / 0.99977；4.4e-5 / 6.2e-5
- C-cls：1.0 / 1.0；8.8e-6 / 1.8e-5
- A-reg：0.98813 / 0.99032；0.0182 / 0.0112
- C-reg：0.99602 / 0.98562；0.0116 / 0.0448

两条件均未达到。是否应用 2A 对照由研究者按 HOOK-6 判定。

## 5. 复现

```bash
# 缓存（本机已完成，产物 tmp/plan014-stage1-wide-cache）
python -B PLAN-014/stage1_data.py --wide --cache tmp/plan014-stage1-wide-cache \
  --train-count 20000 --val-count 1000 --test-count 500
python -B PLAN-014/stage1_wide_cache.py --cache tmp/plan014-stage1-wide-cache \
  --out tmp/plan014-wide-full/cache-audit.json
# 十组派发（等空卡、最多 3 卡、占卡不撒手）
python -u PLAN-014/stage1_dispatch.py --cache tmp/plan014-stage1-wide-cache \
  --runs tmp/plan014-wide-full --k 144 --seeds 42 1234 --max-cards 3
```

## 6. 未做的事

- 未跑测试集、未做选头冻结（按交接单停在验证集审阅）。
- 未做 2A 对照（HOOK-6 数值见第 4 节）。