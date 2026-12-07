# PLAN-013 执行参数变更记录（2026-12-07）

本文件只记录**执行参数**的变更与依据。模型、数据、损失、优化器、学习率、epoch 数、注入规则均未改动。

## 1. 依据：第 1 阶段实测与原配方对照

| 运行 | 每个 epoch 墙钟 | 来源 |
|---|---:|---|
| PLAN-013 `D-write`（2L16H128，微批 4） | **4,120 s ≈ 68.7 min** | `tmp/runs/plan013-smoke-oldcode/D-write-2L16H128-s42/metrics.json` 的 `seconds` |
| PLAN-013 `D-read`（同上） | **≈ 75 min** | 同目录 `last.pt` 写入时间 − `run.json` 写入时间 |
| 原 C0（4L384，batch 16，50,000 图） | **≈ 2,480 s ≈ 41 min** | `tmp/runs/C0-M4-MixedN8-32-D12-Vocab128-2Val-100ep/logs/seed1234.log`：`Epoch 54: 74/3125 [00:58<40:24, 1.26it/s]` |

即：参数少约 20 倍的小模型反而比 4L384 慢约 1.7 倍。代码层面的原因是调用次数，不是算力：

- 有效批 32 被拆成 **8 个微批 4**，每 epoch 1,563 次更新 → **12,504 次前向/反向**；原配方是 3,125 次（batch 16）。
- 每次调用内部 BPTT 顺序展开最多 8 轮。
- 每个 epoch 还要评估 **1,000 张 32 节点 ID + 1,000 张 128 节点 OOD**，每题最多 36 轮。

## 2. 本轮变更

| 项 | 原 | 现 | 说明 |
|---|---|---|---|
| `--microbatch` | 4 | **32** | 与有效批 32 相等，更新不再需要梯度累积；调用次数降 8 倍 |
| `--eval-batch` | 4 | **32** | 只影响分批，不影响每图结果 |
| `--gpus` | 1–2 | **1–3**，本轮用 3 张 | H100 单卡显存远大于本模型需求（588,199 参数） |
| 调度 | 按 D/C/A/B 分阶段配对 | **六个 job 平铺，3 卡并发（3+3 两批）** | 六组 → 两批跑完 |
| 阶段 | 1 → 10 → 100 三次启动 | **一次跑到 100** | 每 epoch 都写 `metrics.json` 与 `epoch-NNN.pt`，无需分段可见性 |
| 权重保存 | 仅 epoch 1/10/…/100 的 `weights-*` | **每 epoch `epoch-NNN.pt`**；每 50 epoch 按 OOD loss 排序出 `stage-XX-top1/2/3.pt` 与 `stage-XX-last.pt` | 需求：每 50 epoch 的 top-3（128 验证）+ last |

## 3. 已记录的字段

- `run.json → identity`：`microbatch`、`eval_batch`、`data_sha256`（train/id/ood 三份）、`source_sha256`（含 `train.py`）、模型配置、优化器。
- `metrics.json` 每 epoch 行新增：`train_seconds`、`id_seconds`、`ood_seconds`（原 `seconds` 保留为总计）。
- `stage-XX-topN.pt` 内记 `epoch`、`ood_loss`、`id_loss`；`stage-XX-last.pt` 同。

## 4. 已知代价（必须与结果一起读）

1. 微批从 4 改到 32 后，**dropout 的随机序列改变**，因此结果不会与微批 4 的运行逐位相同。更新在数学上等价（梯度按图数加权平均），六组使用同一设置，组间比较仍然同协议。
2. 因为 `identity` 里含 `source_sha256` 与 `microbatch`，**旧代码 / 旧微批产生的 checkpoint 不能续训**；`tmp/runs/plan013-smoke-oldcode/` 那批只作冒烟参考。
3. 每 epoch 存一份权重：588,199 参数 × 4 字节 ≈ 2.4 MB/份，100 epoch ≈ 0.24 GB/组，六组约 1.4 GB。

## 5. 复现命令

```bash
CUDA_VISIBLE_DEVICES=0,2,4 python PLAN-013/demo.py \
  --gpus 0 1 2 --seed 42 --epochs 100 --microbatch 32 --eval-batch 32 \
  --out tmp/runs/plan013-small-s42
```

## 6. 第二个瓶颈：线程超订（实测后追加）

只调大 batch 后，三个进程仍各自占用约 **25 个 CPU 核**（`ps` 的 `TIME` 在 18 分钟墙钟内累计 7 小时 43 分），GPU 近乎空闲，一个 epoch 仍跑不完。原因：PyTorch 默认线程数按 192 核机器开满，三个进程互相超订。

隔离测量（`CUDA_VISIBLE_DEVICES=4`，`OMP_NUM_THREADS=8`）：

| 组件 | 实测 |
|---|---:|
| 一次训练更新（batch 32、8 轮 BPTT、C 组） | **0.17 s** |
| 训练一个 epoch（1,563 次更新） | ≈ 4.4 min |
| ID 评估 1,000 题 | 15 s |
| OOD 评估 1,000 题 | 63 s |

修复：`train.py` 启动时 `torch.set_num_threads(PLAN013_THREADS, 默认 8)`，启动命令带 `OMP_NUM_THREADS=8 PLAN013_THREADS=8`。线程占用降到每进程约 3.5–4 核。

修复后的稳态（`tmp/runs/plan013-small-s42`，100 epoch 运行中，epoch 1–6）：

| 组 | 训练 | ID | OOD | 合计/epoch | 100 epoch |
|---|---:|---:|---:|---:|---:|
| D-read | 97 s | 1 s | 16 s | **115 s** | 3.2 h |
| C-clean | 225 s | 8 s | 50 s | **280 s** | 7.8 h |
| D-write | 370 s | 10 s | 58 s | **445 s** | 12.4 h |

差异来自供体年龄：write 的供体要多跑一步、read 的供体与接收题同轮界，因此 D-write 最贵、D-read 最便宜。

按 3 卡两批（先 D-write/D-read/C，后 A/B-write/B-read）估计，六组总墙钟约 **25 小时**（第二波按 A≈C、B-write≈D-write、B-read≈D-read 估）。相比原设置（69 分钟/epoch，约 19 天）提速约 18 倍。

## 7. 本轮运行标识

- 输出：`tmp/runs/plan013-small-s42/`
- 启动：`CUDA_VISIBLE_DEVICES=4,7,5`（三张当时显存占用最低的卡），`--gpus 0 1 2`
- `--seed 42 --epochs 100 --microbatch 32 --eval-batch 32 --stage 50 --top-k 3`
- 环境：`OMP_NUM_THREADS=8 PLAN013_THREADS=8`
- 每组的 `run.json → identity` 记录 `microbatch 32`、`eval_batch 32`、三份 `data_sha256`、`source_sha256`（含 `train.py`）
