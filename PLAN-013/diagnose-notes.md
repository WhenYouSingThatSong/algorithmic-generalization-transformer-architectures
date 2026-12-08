# PLAN-013 诊断脚本（教师强制 vs 自由运行、逐深度错误来源）

只读权重、只推理、不训练。脚本 `PLAN-013/diagnose.py`；原始输出在同目录 `diag-ab.csv`、`diag-cd.csv`。

## 1. A/B 部分（有效）

预设 `ab`：A-clean / B-write / B-read × epoch 30/100 × teacher/free，同一批 1,000 道 32 节点 ID 题。

- 只统计**本轮首次应算出的节点**（`info[...,0] == round`），按操作数个数（`info[...,1::2] >= 0` 计数）拆成 1/2/3。
- 名字 = VARIABLE 头正确数；值 = VALUE 头正确数；两者分开记，另记"两者都错"和"预测为 EMPTY"。
- teacher：每轮输入用 `teacher_target`（深度 ≤ 当前轮的值全部取真值），只考单步。
- free：模型自己的预测回填（与 `rollout(training=False)` 相同的回填方式）。

汇总（全轮合计，每个节点只在其所属轮计一次）：

| 组 | epoch | 方式 | 1 操作数 | 2 操作数 | 3 操作数 | 名字正确率 |
|---|---:|---|---:|---:|---:|---:|
| A | 30 | teacher | 100.00% (14,694) | 100.00% (8,631) | **17.10%** (8,675) | 100% |
| A | 100 | teacher | 100.00% | 100.00% | **32.53%** | 100% |
| A | 30 | free | 85.18% | 57.49% | 10.95% | 100% |
| A | 100 | free | 88.28% | 65.50% | 21.83% | 100% |
| B-write | 30 | teacher | 100.00% | 22.71% | 3.85% | 100% |
| B-write | 100 | teacher | 100.00% | 100.00% | 7.57% | 100% |
| B-write | 30 | free | 74.99% | 10.25% | 1.98% | 100% |
| B-write | 100 | free | 82.82% | 52.42% | 4.69% | 100% |
| B-read | 30 | teacher | 100.00% | 99.99% | 16.59% | 100% |
| B-read | 100 | teacher | 100.00% | 100.00% | 18.04% | 100% |
| B-read | 30 | free | 85.37% | 57.25% | 10.59% | 100% |
| B-read | 100 | free | 85.54% | 58.26% | 12.13% | 100% |

要点（只报数据）：

1. **名字（VARIABLE 头）在全部 12 个配置里 100% 正确**，错的全是 VALUE 头。
2. 教师状态下 1、2 操作数的单步已经拟合（100%，B-write e30 的 2 操作为例外 22.71%）；**3 操作数始终很差（3.85–32.53%）**，且大量预测直接是 EMPTY（A e30 的 8,675 个里 1,004 个 EMPTY）。
3. 自由运行额外损失：1 操作数降到 82.8–88.3%，2 操作数 52.4–65.5%。
4. 每组自由运行**第一处**出错都出现在 round 1 的 3 操作数节点（A e30：950 个里 718 个值错，名字 0 错）。

## 2. C/D 部分（**结果无效，待查**）

预设 `cd`：C-clean 与 D-write × epoch 30/100，同一批 1,000 张 128 节点 OOD 图，free，逐轮逐深度。

**`diag-cd.csv` 目前的数字不能用**：depth ≥ 1 的所有节点都报"值正确 0%、全部 EMPTY"，与真实评估矛盾（C 的 OOD 节点值正确率 88.8%）。

矛盾证据：

- 用 `rollout` 在 4 张 OOD 图上跑 C e100：末轮节点正确率 0.760。
- 用独立探针循环（同一权重、同样前向）在同样的 4 张图上：round 0/1/2/3 的 due 节点分别 24/36/38/38，**全部正确**。
- 调用 `diagnose()` 用同样 4 张图：同一位置变成 0 正确、全 EMPTY。

即 bug 在 `diagnose()` 内部（很可能在分块 `read_batch` 与每轮状态推进的交互处），不在模型。仍未修好。

## 3. 复现

```bash
CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=8 PLAN013_THREADS=8 python PLAN-013/diagnose.py \
  --preset ab --out tmp/runs/plan013-diag/diag-ab.csv --device cuda:0
CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=8 PLAN013_THREADS=8 python PLAN-013/diagnose.py \
  --preset cd --out tmp/runs/plan013-diag/diag-cd.csv --device cuda:0
```

权重：`tmp/runs/plan013-small-s42/<组>-2L16H128-s42/epoch-{030,100}.pt`（六组都在）。

## 4. 需要检查的点

1. `diagnose()` 里连续组（C/D）的每轮状态推进是否与 `rollout()` 完全一致（`h = model.token_embedder(x)` 后逐轮 `h, logits = model(h, True)`）。
2. 分块 `training.read_batch((y, info), torch.arange(start, stop), tok)` 是否等价于 `evaluate()` 的取批方式（`evaluate` 是按时间预算分组的）。
3. `depths`/`fan_in` 是否应来自切片后的 `ii`（现在已经是）。
4. 教师模式对连续组不适用（当前预设只对 A/B 跑 teacher）。