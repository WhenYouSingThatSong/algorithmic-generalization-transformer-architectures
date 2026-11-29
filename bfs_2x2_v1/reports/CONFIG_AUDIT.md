# BFS 2×2 v1 — 第一阶段配置审计报告

状态：第一阶段（实现 + CPU 测试 + smoke）完成。**未启动 GPU 预检，未启动正式训练。**
机器可读数据：`reports/config_audit.json`（配置差异、有效行为、源码哈希）、`reports/test_results.json`（31 项单测细节）、`reports/smoke_results.json` 与 `smoke/summary.json`（smoke）。

复现命令（均在 `new/bfs_2x2_v1/` 下，CPU）：

```bash
CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu /data2/cuiyuehan/venvs/clrs-new/bin/python tests/run_all.py
CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu /data2/cuiyuehan/venvs/clrs-new/bin/python tests/run_smoke.py
CUDA_VISIBLE_DEVICES= /data2/cuiyuehan/venvs/clrs-new/bin/python scripts/config_audit.py
```

---

## 1. 隔离与历史文件

- 全部新代码位于 `new/bfs_2x2_v1/`。历史数据集（`runs/bfs_paper_aligned_data/*.pt`）与旧 checkpoint 只读引用，加载前校验 SHA256。
- `new/bfs/`、`new/runs/`、`new/reports/` 中没有任何文件的修改时间晚于 `BFS_2X2_AUDIT.md`（最新均为 06:02 的 BFS 整理移动）。
- 阶段输出目录隔离：smoke → `smoke/`，GPU 预检 → `precheck/`（未创建），正式 → `runs/`（空）。脚本拒绝跨阶段写入、拒绝覆盖已存在的评估文件。
- GPU 闸门：任何 CUDA 使用都要求 `BFS2X2_GPU_APPROVAL` 精确等于阶段名（`precheck` / `formal`）；smoke 强制 CPU。正式阶段拒绝一切契约覆盖参数（`--train-limit` 等）。

目录结构（相对审计提案多了 `core/`、`smoke/`、`precheck/`）：

```
configs/  train_base.yaml  backbone_{4L384,2L256}.yaml  groups/{A,B,C,D}.yaml
core/     contract.py data.py semantics.py evaluation.py recovery.py runtime.py
models/   looped_bfs.py corruption.py rollout.py
scripts/  train.py evaluate.py recovery_eval.py make_recovery_plan.py gpu_queue.py summarize.py config_audit.py common.py
data/     recovery_plan_n{32,64,128}.pt  recovery_plan_manifest.json
tests/    run_all.py run_smoke.py test_*.py helpers.py
reports/  本报告、config_audit.json、test_results.json、smoke_results.json
smoke/    8 个 smoke run + summary.json
runs/     （空，正式 24 run 的目标目录）
```

## 2. 实验契约

`core/contract.py::build_config(capacity, group)` 由 `train_base.yaml` + backbone + group 文件合成，`assert_contract()` 强制：

- 组文件只能包含 `group`、`latent`、`self_correction` 三个键，出现其它键直接报错；
- 同一容量内任意两组的配置差异只能落在 `{group, latent, self_correction}`；
- 跨容量（同组）的差异只能落在 `backbone.*`、`capacity`、`backbone_sha256`。

共享契约哈希 `shared_contract_sha256 = 58df03cf…cd34`，8 个 (容量, 组) 配置完全相同。

### 2.1 实测配置差异（`config_audit.json → pairwise_differences`，两容量完全一致）

| 对比 | 唯一差异 |
|---|---|
| A–B | `self_correction: false → true` |
| C–D | `self_correction: false → true` |
| A–C | `latent: discrete → continuous` |
| B–D | `latent: discrete → continuous` |
| A–D | `latent` + `self_correction` |
| 4L384 A – 2L256 A | `backbone.hidden_size 384→256`, `backbone.num_layers 4→2`, `backbone_sha256`, `capacity` |

backbone 哈希：4L384 = `4f20f3b6…`（与历史 `strict_unlocking_B` 相同），2L256 = `20e69276…`（与历史 `strict_unlocking_A` 相同）；`causal_attn: false`。

### 2.2 四组共享的设置（`train_base.yaml`）

| 项 | 值 |
|---|---|
| 训练数据 | `train_n32.pt`，50,000 图，seed 710003，sha `e23a2684…` |
| 验证 / 测试 | `val_n128.pt`（1,000）；`test_n{32,64,128}.pt`（各 1,024） |
| 优化器 | AdamW lr 1e-3，betas (0.9, 0.999)，eps 1e-8，wd 0.01，无 scheduler，无梯度裁剪 |
| 批与步数 | batch 32，100 epoch × 1,563 = 156,300 更新；每 epoch 无放回打乱，生成器以 run seed 为种子 |
| 精度 | float32，matmul precision medium |
| rollout | **free_running**（四组相同；训练代码从 `rollout.mode` 读取） |
| 初始状态 | parent = self，reach = source，hidden = 0 |
| 步数 | max(有效 hint 数) − 1（至少 1），终止后吸收 |
| loss | pointer CE ×1.0 + reach BCE ×1.0，节点与图平均后再对步平均；目标 = teacher hint t+1；**无额外损失项** |
| 选择 | 最后一个 epoch（不依据验证集挑选） |
| 种子 | 42, 1234, 2025 |
| 评估 | 12 loops，尺寸 32/64/128 |

只有纠错训练相关字段（`corruption.*`）在 `self_correction=false` 时不生效。注意：A/C 也会抽取污染计划，只是不应用，因此四组的 RNG 流完全一致。

### 2.3 实测有效行为（`config_audit.json → effective`，两容量完全一致）

| 组 | 反馈是否严格 one-hot | hidden 是否回传 | `hidden_input` 是否有梯度 | 强制污染批次是否被污染 | rollout | 参数量 (4L384 / 2L256) |
|---|---|---|---|---|---|---|
| A | 是 | 否 | 否 | 否 | free_running | 8,794,373 / 2,256,389 |
| B | 是 | 否 | 否 | **是** | free_running | 同上 |
| C | 否（softmax/sigmoid） | 是 | 是 | 否 | free_running | 同上 |
| D | 否 | 是 | 是 | **是** | free_running | 同上 |

同容量内参数清单、形状以及 seed 42 的初始化逐张量相同（`test_parameter_inventory_and_initialization_identical_within_capacity`）。连续组的 `hidden_input` 参数在离散组中同样存在，只是不接收输入（zero hidden），因此参数量相同。

## 3. B/D 污染语义匹配

实现：`models/corruption.py`。污染计划由独立的 CPU 生成器（种子 = run seed + 1,000,003）为每个 batch 抽取：batch 硬币（p=0.05）、token 掩码（p=0.5，候选为在 teacher hint t 中新到达的节点）、Parent 目标（在全部节点上均匀，可等于当前值）、Reach 目标位（均匀）。所有张量每批都会抽取，与组别和硬币结果无关。

- Parent：交换当前行的 argmax 与目标列。在 one-hot 行上它与 one-hot 替换完全等价；在 softmax 行上它保持行内数值的多重集（不改变分布形状），只改变峰值位置。
- Reach：若解码值不等于目标位，则翻转（连续：p → 1−p）。
- 被污染的条目做 detach，hidden 不污染，未掩码条目逐位不变。

| 检查 | 结果 |
|---|---|
| 同图、同节点、同时刻的掩码 B ≡ D | 是（逐位） |
| 目标 Parent / Reach 位 B ≡ D | 是 |
| 7,671 个被污染节点上，相对 teacher 的错误数 B ≡ D | Parent 7,452（97.1%，期望 31/32 = 96.9%）；Reach 3,840（50.1%，期望 50%）；任一字段 98.6% |
| 污染后解码值等于目标 | 100% |
| 未掩码条目被改动 | 0 |
| A/C（开启污染计划）≡ B/D（关闭污染），同权重时 | loss 逐位相等 |
| 污染计划流与组别、硬币结果无关 | 是 |
| 恢复目标 = teacher(t+1) | 是；"recovery loss" 只是同一 loss 在被污染节点上的子集日志 |
| swap 与 onehot 操作 | 均已实现；onehot 仅用于消融（`recovery_eval.py --operation onehot`） |

**smoke 训练期间实测**（64 次更新，见 `smoke/*/metrics.jsonl`）：

| 容量 | epoch | B 污染批次 / 节点 | D 污染批次 / 节点 | Parent 错误率 B / D | Reach 错误率 B / D | 解码=目标 | 未掩码改动 |
|---|---|---|---|---|---|---|---|
| 4L384 | 1 | 1 / 483 | 1 / 483 | 96.89% / 96.89% | 49.69% / 49.69% | 100% / 100% | 0 / 0 |
| 4L384 | 2 | 1 / 495 | 1 / 495 | 97.17% / 97.17% | 52.73% / 52.73% | 100% / 100% | 0 / 0 |
| 2L256 | 1 | 1 / 483 | 1 / 483 | 96.89% / 96.89% | 49.69% / 49.69% | 100% / 100% | 0 / 0 |
| 2L256 | 2 | 1 / 495 | 1 / 495 | 97.17% / 97.17% | 52.73% / 52.73% | 100% / 100% | 0 / 0 |

"相对模型自身状态的改变率" 在 B/D 之间略有不同（例如 4L384 第 1 个 epoch：94.2% vs 95.5%），因为被污染前的模型状态本来就不同。这是预期行为，不属于契约项。

## 4. 旧 checkpoint 前向等价性

`tests/test_equivalence.py` 用新代码严格加载（`strict=True`，子模块名与旧代码相同）5 个旧 checkpoint，在固定测试批次上与旧实现逐步对比：

| 旧 run | latent / 容量 | rollout n32 / n128 最大差 | 解码一致 | loss 差 | 梯度最大差 |
|---|---|---|---|---|---|
| A (2L256) | discrete / 2L256 | 0 / 0 | 是 | 0 | 0 |
| AL (phase2, 4L384) | discrete / 4L384 | 0 / 0 | 是 | 2.9e-11 | 0 |
| B (4L384) | discrete / 4L384 | 0 / 0 | 是 | 4.7e-10 | 0 |
| C (2L256) | continuous / 2L256 | 0 / 0 | 是 | 0 | 0 |
| D phase2 (2L256) | continuous / 2L256 | 0 / 0 | 是 | 2.9e-11 | 0 |

离散旧 run 用 `teacher_forced` 模式比较 loss 和梯度，以匹配旧训练方式；连续旧 run 用 `free_running`。`teacher_forced` 模式仅为此测试保留，正式训练不使用。所有梯度的有无模式一致。

## 5. 反馈与梯度路径

| 检查 | 结果 |
|---|---|
| 离散反馈前向 | 行最大值均值 1.0（严格 one-hot），hidden 恒为 0 |
| 连续反馈前向 | 行最大值均值 0.055（softmax），hidden 平均绝对值 0.81 |
| 跨步梯度：step2 loss 对 step1 logits | A 0.0156（straight-through），C 0.0136（soft）。两种 latent 都存在跨步梯度，量级不同是构造所致 |
| `hidden_input` 梯度 | A 为 None，C 为 431.1 |
| `static_off` | 输出与 adj/source 无关；正常 step 有关 |
| padding | 不影响 loss |

## 6. 恢复评估协议（固定计划）

`data/recovery_plan_n{32,64,128}.pt` 由 `make_recovery_plan.py` 生成，`--verify` 可逐位复现。每图一个目标节点，在深度 ≥ 2 的节点中均匀抽取（不存在时取深度 1）；注入 loop 为最大 hint 长度，之后跑 8 个 loop；有三种条件：Parent→self、Reach→0、两者都改；有两种起点：natural、teacher。对四组完全相同。

| n | seed | 注入 loop | 目标深度分布 |
|---|---|---|---|
| 32 | 6062059 | 5 | {2: 900, 3: 124} |
| 64 | 6062091 | 4 | {2: 1009, 3: 15} |
| 128 | 6062155 | 4 | {2: 1023, 3: 1} |

## 7. 单元测试

`tests/run_all.py`：**31 passed，0 failed**（CPU，约 45 秒）。分组：contract 5、semantics 2、feedback/gradient 4、corruption 9、equivalence 5、recovery plan 2、runtime 4。此前报告的 36 项中有 5 项是被误收集的 `test_batch` 辅助函数；重命名为 `fixed_test_batch` 后已不再被收集。

## 8. Smoke test

`tests/run_smoke.py`（CPU，约 10 分钟）：2 个容量 × ABCD，seed 42，`--train-limit 1024 --epochs 2 --val-limit 64`（每 run 64 次更新），然后评估 n32/n128（6 loops，32 图）和恢复评估（16 图）。

| 检查 | 结果 |
|---|---|
| 8 个 run 训练 → 评估 → 恢复 → 汇总全流程 | 通过 |
| 已完成 run 的 resume 为 no-op | 通过 |
| 配置变更后 resume 被拒绝 | 通过 |
| 覆盖已存在的评估文件被拒绝 | 通过 |
| summarize 输出 cell 均值/标准差、配对差 B−A、D−C 与交互项 | 通过（smoke 中每格 n=1，std 为 null） |

smoke 只训练了 64 次更新，指标没有科学意义（exact/semantic FS 全为 0），这里只证明管线可以运行。有一点需要在 GPU 预检中重点观察：natural 起点的恢复评估要求目标节点在注入时刻的 clean 轨迹中有效，未训练模型几乎不满足（多数格 n=0 或 1 个合格图）。这一合格率依赖训练程度。

## 9. 残余混杂与需要您确认的偏离

1. **A/B 的 rollout 偏离论文。** 论文和旧 A/B 使用 teacher forcing（无跨步梯度）；本契约要求四组统一使用 free-running。离散组用 straight-through 跨步反传，连续组用 soft 反传。这样能保证 2×2 只改变两个因子，但新 A/B 与旧 A/B 以及论文设置都不可直接比较。
2. **latent 因子是一个捆绑因子。** 它同时改变三件事：反馈分布（one-hot vs soft）、hidden 通道（无 vs 有）、梯度形态（straight-through vs soft）。2×2 只能把它们作为整体归因。
3. **污染会沿 rollout 传播。** 由于 free-running，B 和 D 中的污染会在后续步骤持续影响状态。这与论文 B（teacher forcing 下每步重置）不同，但在新 B 与 D 之间一致。
4. **swap 对连续状态是保形扰动**，但仍是对 softmax 行的人为操作；one-hot 替换作为消融保留。teacher 起点的恢复协议向连续模型输入 one-hot 状态，会引入分布偏移，应主要看 natural 起点。
5. **污染率低，轨迹短。** 批次硬币 p=0.05（200 批实测 0.045），被污染节点约占所有节点-步的 0.5%。训练深度直方图为 {2: 7126, 3: 42070, 4: 795}；恢复目标在 n=64/128 时几乎全是深度 2。纠错能力的可观测窗口很窄。
6. **验证集**：n=128 上 exact FS 预计接近 0，因此只用于监控，不用于选择模型（固定取最后一个 epoch）。
7. **B/D 的 "changed vs model" 计数**：单测中二者相等只是因为同初始化；这不是契约项，训练时会分化（见第 3 节）。
8. **容量是独立的块**：跨容量比较同时改变了深度和宽度，只做描述性比较。

## 10. 下一步（需您单独批准）

- GPU 预检：`precheck/` 中 8 个 job（2 容量 × ABCD，短训练），需要 `BFS2X2_GPU_APPROVAL=precheck`。可用 `scripts/gpu_queue.py --stage precheck --dry-run` 先查看任务列表。
- 预检通过后再确认正式的 24 个 run（`BFS2X2_GPU_APPROVAL=formal`）。
