# BFS 2×2 Self-Correction 矩阵：只读审计

审计日期：2026-11-24。范围：`new/bfs/`、`new/runs/bfs_*`、`new/reports/bfs_*`、论文原代码 `new/experiments/model.py` 与配置。
本阶段未修改任何生产代码、配置、checkpoint、报告；未启动训练；实证检查全部在 CPU 上完成（`CUDA_VISIBLE_DEVICES=` 空），未写入任何结果文件。

---

## 0. 结论摘要

1. **现有 A/B/C 不是 2×2 的三个格子。** 它们之间同时变化了：状态表示、训练方式（教师强制 vs 自由递归）、hidden 通道、模型容量、污染类型。只有部分配对是干净的。
2. **现有 B 与 A 容量不同**：B 4 层 / 384 维 / 8.79M 参数；A、C 2 层 / 256 维 / 2.26M 参数。
3. **现有 C 的 Gaussian hidden 噪声没有产生语义错误。** 在三个已训练 C 模型上，约 2,700 个被污染节点中，parent 与 reach 解码变化均为 **0**。它只是 hidden 扰动，不能算纠错训练。
4. **Phase2 已有的 “D” 不是 “连续 + 纠错”。** `clrs_bfs_phase2_v2.py` 中 D 完全不污染，代码上等于“去掉噪声的 C”。按本次定义，它恰好就是**新的 C**。
5. **Phase2 的 AL** 等于“用 B 的 4L/384 架构、不污染的 A”，与旧 B 构成**唯一已存在的干净离散配对**。
6. **不存在**多步纠错、额外恢复损失或额外过程监督目标。所有组都只有逐步算法状态监督（CE + BCE），这本身就是论文的 algorithmic supervision。
7. **真正的 “连续 + 语义纠错训练” 的 D 目前完全没有实现。**
8. 训练期验证指标（n=128，严格 CLRS parent）对所有组几乎都是 0，没有信息量；需要改用 Semantic FS。

---

## 1. 实际执行路径（不按名称推断）

正式 A/B/C 入口：`bfs/run_bfs_aligned.py` → `bfs/clrs_bfs_aligned.py` → 继承 `bfs/clrs_bfs_v2.Model` → 继承 `bfs/clrs_bfs_scale.Model`。
Phase2 AL/D 入口：`bfs/run_phase2_queue.py` → `bfs/clrs_bfs_phase2.py` → `bfs/clrs_bfs_phase2_v2.py`。后者与 `clrs_bfs_v2.py` 仅差 4 行（已 diff 核对）。

| 环节 | 实际使用 | 未使用（易误读） |
|---|---|---|
| 模型 | `clrs_bfs_aligned.Model`：从 yaml 读论文架构，替换 `self.enc` | `clrs_bfs_scale.Model.__init__` 里 `cfg(128,h,2,8)` 构建的编码器被覆盖 |
| 单步前向 | `clrs_bfs_v2.Model.step`（L27–46） | `clrs_bfs_scale.Model.step` |
| 状态编码 | `step` 内直接返回 `nxt` | `clrs_bfs_scale.encode_state`（straight-through），**正式路径不用** |
| 训练 loss | `clrs_bfs_v2.train_loss`（L79–97） | `clrs_bfs_scale.train_loss` 中的“辅助恢复损失”（L122–128），**正式路径不用** |
| 污染 | `clrs_bfs_v2.discrete_noise` / `continuous_noise` | `clrs_bfs_scale.corrupt` |
| 验证 | `clrs_bfs_aligned.validate`（L61–71） | — |
| 测试 | `clrs_bfs_v2.evaluate` + `recovery` | — |
| 输入编码 | 节点特征 `(s,pos,r,deg/n,diag p)` → 线性；邻居均值、`p@base` parent 读取；pointer 头 = q·k + edge_bias(adj,eye,p)；reach 头 | — |

---

## 2. 四组现有代码对应关系

| 本次定义 | 状态 | 训练方式 | 纠错 | 架构 | 现有最接近的 run | 是否可直接当作该格 |
|---|---|---|---|---|---|---|
| A 离散 / 无纠错 | hard one-hot | 教师强制 | 无 | 2L/256 | `bfs_paper_aligned_v1/A_*` | 是（2L/256 版本） |
| A 离散 / 无纠错 | 同上 | 同上 | 无 | 4L/384 | `bfs_phase2_v1/AL_*` | 是（4L/384 版本） |
| B 离散 / 纠错 | hard one-hot | 教师强制 | 离散字段替换 | 4L/384 | `bfs_paper_aligned_v1/B_*` | 是，但只能与 AL 配对，不能与 A 配对 |
| C 连续 / 无纠错 | soft + hidden | 自由递归 + BPTT | 无 | 2L/256 | `bfs_phase2_v1/D_*` | **是**（名称是 D，内容是新 C） |
| “旧 C” | soft + hidden | 自由递归 + BPTT | hidden Gaussian | 2L/256 | `bfs_paper_aligned_v1/C_*` | 否。噪声无语义效果，只能作为 D 的 hidden 消融 |
| D 连续 / 纠错 | soft + hidden | 自由递归 + BPTT | 语义污染 | — | **不存在** | — |

因此目前已有两组干净配对，但容量不同：离散 AL ↔ B（4L/384），连续 D(phase2) ↔ C(旧)（2L/256，而且旧 C 的“纠错”无效）。没有任何一个容量下四格齐全。

---

## 3. 每组实际状态反馈路径

代码：`clrs_bfs_v2.py` L27–46（step），L79–97（train_loss）。

### A（以及 AL）
- **训练**：每一轮开始前，状态被**整体替换成教师状态** `(one_hot(pi_t), reach_t, h)`（L88–90）。模型自己的预测从不回传，等价于论文 `use_teacher_pred_for_next_loop: true` 的单步转移训练。
- 回传的 `nxt = (one_hot(argmax pl), (rl>0), zeros)`：argmax 不可导，hidden 恒为 0，`hidden_input` 层存在但不参与计算。
- **实证**：只对第 2 轮输出计算 loss 时，第 1 轮 logits 的梯度为 `None`，**不存在跨轮梯度**。
- **测试 / 验证**：自由递归，回传 hard argmax 状态。训练与测试之间存在 exposure bias，这与论文设定一致。

### B
- 与 A 完全相同的教师强制路径，只多了污染（见第 4 节）。
- 污染作用在当轮的教师状态上；**下一轮又被教师状态整体覆盖**，所以污染**不会**在 rollout 中延续，只训练“一步恢复”。

### C（旧 C 与 phase2 D 相同）
- **训练**：从 `initial`（parent = 自身、reach = source、h = 0）开始**自由递归**，每轮回传 `(softmax(pl), sigmoid(rl), z)`（L42–43），并且 `inp += hidden_input(h)`。
- `z` 与 soft 字段都**未 detach**，**存在跨轮 BPTT**（实证：第 1 轮 logits 获得非零梯度 0.0169）。
- 每轮监督目标是教师的下一状态 `teacher(t+1)`，与 A/B 相同。
- **测试**：同样的 soft + hidden 自由递归。

**关键混杂**：A/B 与 C/D 的差异不只是“离散 vs 连续”，还包括：
1. 教师强制单步训练 vs 自由递归 + BPTT；
2. C/D 有 hidden 通道，A/B 没有；
3. C/D 训练时能看到自己的错误，A/B 训练时从未看到。

所以行间比较（A vs C）回答的是“**状态表示族**（离散教师强制 vs 连续自由递归）”的差异，不是纯粹的表示差异。这一点必须写进结论，或者另做消融（见第 8 节）。

---

## 4. 每组实际纠错训练机制

### 论文原实现（`experiments/model.py` L420–444、L511–517）
batch 级硬币 `corruption_prob=0.05`；只污染“上一轮刚算出”的位置（`corruption_strategy: last`）；每个位置以 `tokenwise_corruption_prob=0.5` 被替换成随机值，**允许抽到原值**；教师强制并行训练；**没有单独的恢复损失**，被污染的 batch 使用同样的下一步 loss。

### B（`discrete_noise`，L62–69）
- 与论文机制一一对应：batch 概率 0.05；候选 = 当轮新访问节点（`candidates`，L55–59，对应 `last`）；token 概率 0.5；pointer 替换为随机 one-hot（可能等于原值），reach 替换为随机 {0,1}。
- 被污染 batch 的**每一轮**都会污染。
- **实证语义错误率**（n=32 测试图，900 个被选节点）：pointer 实际改变 877（97.4%），reach 实际改变 438（48.7%）。这与理论值 (n−1)/n 和 1/2 一致。
- 不持续：下一轮被教师状态覆盖。
- 没有单独的恢复损失，也没有记录污染位置的 loss 或恢复率。

### 旧 C（`continuous_noise`，L72–76）
- 同样的 batch / 候选 / token 日程，但**只给 hidden `h` 加高斯噪声**：`h + N(0,1)·RMS(h)·0.1`，RMS 下限 0.1。p、r 字段不变。
- 第 0 轮 h = 0，噪声标准差只有 0.01。
- **实证**（三个已训练 C 模型，自由递归，每个 seed 约 900 个被污染节点）：被污染节点的 pointer 解码变化 = **0**，reach 解码变化 = **0**，任何图在任何一轮出现解码变化 = **0**，后续 1–4 轮仍有差异 = **0**。hidden 的平均 RMS 约 0.13–0.15。
- **结论**：这是不产生语义错误的 hidden 扰动 / 正则，**不属于 Self-Correction 训练**。按新定义，旧 C 应归为“C + hidden 噪声正则”，最多作为 D 的一个消融，不能作为 C，也不能作为 D。

### Phase2 D
`corrupt_batch = m.group in ('B','C')`（`clrs_bfs_phase2_v2.py` L84），所以 **D 不做任何污染**，但 `config.json` 仍写着 `continuous_sigma: 0.1`，容易误读。

### 多步纠错 / 过程监督 / 额外目标
正式路径中**都没有**。`clrs_bfs_scale.train_loss` 里的“从干净状态出发的辅助恢复损失”不在正式路径中。

---

## 5. 已有代码与缺失代码

### 可以复用（以只读方式引用，或复制到新目录后改造）
- 单步前向结构（`clrs_bfs_v2.Model.step`）与论文架构加载（`clrs_bfs_aligned.Model`）。
- 固定数据：`runs/bfs_paper_aligned_data/{train_n32,val_n128,test_n32,test_n64,test_n128}.pt`，按 SHA256 只读使用。
- 固定 epoch 与 shuffle、checkpoint 与 RNG 断点续训、配置一致性断言（`clrs_bfs_aligned.main`）。
- 语义验证器：`reports/bfs_phase5/evaluate_phase5.py` 中的 `distances` / `validity` / `metric`（合法最短路 parent、Semantic FS），已有自测。
- 干预框架思路：`reports/bfs_phase6/run_phase6.py` 中的 `wrapper`（static_off、parent_read_off、hidden_off、restart 对照），可用于回答“恢复是否依赖重新读取原始输入”。
- 离散污染 `discrete_noise` 与候选定义 `candidates`。

### 缺失
1. **真正的 D**：连续状态 + 有语义的污染。
2. 统一的组定义：用 `latent ∈ {discrete, continuous}` × `self_correction ∈ {off, on}` 两个独立开关，取代字符串组名分支。
3. 污染统计：每个 batch 的污染率、实际语义错误率、被污染节点的单步恢复率。
4. 损失拆分：pointer CE、reach BCE、干净 batch 的基础损失、被污染节点的恢复损失分开记录。只记录，不改变训练目标。
5. 验证 loss（目前没有），以及验证 Semantic FS（目前只有严格 parent 指标，在 n=128 上几乎为 0）。
6. 逐轮轨迹保存（Loop 0 到终止），以及统一的转移指标（Recovery、Retention、Regression、I→V、V→I、错误向子节点传播）。
7. 四组共享的恢复评测计划：同一批图、节点、轮次、污染类型，预先生成并做哈希。
8. 污染随机数与 dropout / 全局随机数分离：目前组之间消耗的全局 RNG 不同（例如 C 每个 batch 抛一次硬币，D 不抛），同一 seed 下 dropout 掩码因此不同；B 与 D 也无法共享同一组污染掩码。
9. 等价性测试：新代码加载旧 A / 旧 phase2-D checkpoint 后，前向输出应与旧代码逐元素一致。

---

## 6. 当前配置中不公平的地方

| # | 问题 | 影响 |
|---|---|---|
| 1 | B 为 4L/384（8.79M 参数），A/C 为 2L/256（2.26M 参数） | A vs B 混入约 3.9 倍容量差异。旧报告中 B 在 n64/n128 上的 Semantic 优势不能归因于纠错 |
| 2 | 旧 C 的“纠错”无语义效果 | B vs C 不是“纠错方式”的比较 |
| 3 | A/B 教师强制，C 自由递归 + BPTT | 行间比较混入训练方式 |
| 4 | C 有 hidden 通道，A/B 没有 | 行间比较混入额外记忆通道 |
| 5 | `recovery()` 给 C 注入的是 one-hot 字段，而 C 平时看到的是 soft 字段 | C 的恢复评测带有分布偏移；Phase6 已注明 |
| 6 | 验证只用严格 CLRS parent，n=128 下各组约等于 0 | 训练期无法监控泛化；在合法替代 parent 存在时会误判 |
| 7 | 各组消耗的全局 RNG 不同 | 同 seed 下 dropout 不配对；B/D 无法共享污染位置 |
| 8 | 没有拆分的 loss 记录，没有逐轮训练指标 | 无法分开报告基础损失与恢复损失 |
| 9 | 轨迹很短：训练集 n=32 的深度直方图为 {2:7126, 3:42070, 4:795}；n=128 测试深度为 2–3 | 多步恢复只有 2–4 轮可观察；“更多循环”主要发生在终态吸收区。泛化维度是图规模，不是深度 |
| 10 | `config.json` 中 phase2 D 写着 `continuous_sigma: 0.1`，实际并未使用 | 记录误导，新实验需要按实际执行路径写配置 |

训练数据、数据顺序（独立 generator，按 seed 固定）、Ground Truth、基础损失定义（逐轮 CE + BCE，按轮平均，短图终态吸收）、优化器（AdamW，lr 1e-3，wd 0.01）、batch 32、100 epochs、156,300 次更新、seed，在所有现有组之间是一致的。

---

## 7. 推荐的四组统一训练配置

| 项 | A | B | C | D |
|---|---|---|---|---|
| latent | discrete | discrete | continuous | continuous |
| self_correction | off | on | off | on |
| 状态回传 | hard one-hot pointer + hard reach | 同 A | softmax pointer + sigmoid reach + hidden z | 同 C |
| 训练递归 | 教师强制单步（论文） | 同 A | 自由递归 + BPTT（旧 C / phase2 D） | 同 C |
| Backbone | **四组相同**（见下） | 相同 | 相同 | 相同 |
| 污染日程 | — | batch 0.05 × 候选 last × token 0.5 | — | 与 B 相同，并且**共享同一组污染随机数** |
| 污染内容 | — | 随机 one-hot pointer、随机 reach（允许抽到原值，与论文一致） | — | 对 soft 字段做**形状保持的语义替换**（见下）；hidden 不动 |
| 训练目标 | 逐轮 CE + BCE | 同 A，不加新项 | 同 A | 同 A，不加新项 |
| 额外记录 | 拆分 loss | + 污染率、语义错误率、恢复损失、单步恢复率 | 拆分 loss | 同 B |
| 数据 / 优化器 / epochs / updates / seeds | 与现有 aligned 一致：train_n32（50k，seed 710003），AdamW 1e-3 / wd 0.01，bs 32，100 epochs，156,300 updates，seeds 42 / 1234 / 2025，无调度、无裁剪、FP32 | 同 | 同 | 同 |
| 选择 | 最后一个 epoch，不按测试选模型 | 同 | 同 | 同 |

**Backbone 建议：四组统一使用 4L / 384 / 16 heads**（论文附录 B.5 中带 error correction 的 “our method” 配置，即 `strict_unlocking_B`）。理由：B = 论文方法本身，保持忠实；A 在这个容量下已有 AL 作为参照。备选是统一使用 2L / 256（论文发布的 checkpoint 配置）。这个选择需要你确认，我不会擅自修改论文配置。

**D 的最小定义**：C 的全部设置不变，只在与 B 相同的批次、轮次、节点上注入语义错误。
- pointer：在被选节点的 soft 概率行中，把当前 argmax 位置与随机目标位置（均匀抽取，允许与原值相同，与论文/B 一致）的概率**互换**。解码后的 parent 一定会变成目标值，而行的熵和形状不变，模型无法通过“锐度”识别哪里被污染。
- reach：随机抽取目标值 {0,1}；若与当前解码值不同，则 `r → 1−r`。
- hidden `z` 保持不变（hidden 噪声作为独立消融）。
- 污染进入 D 的自由 rollout 后会**延续**；B 中则被教师状态覆盖。这是两种训练方式的固有差异，需要如实报告，并同时记录 D 中污染错误在后续各轮的存活率。

另外保留一个 one-hot 替换版的 D（`D_onehot`）作为敏感性消融，便于与 Phase6 的干预口径对齐。

---

## 8. 需要新增的文件（全部位于 `new/bfs_2x2_v1/`，不修改 `new/bfs/`）

```text
bfs_2x2_v1/
  configs/
    backbone_4L384.yaml        从 strict_unlocking_B 复制，仅 causal_attn=false（与现有做法相同）
    backbone_2L256.yaml        备选
    train_base.yaml            数据 / 优化器 / epochs / seeds / 污染日程
    groups/{A,B,C,D}.yaml      latent 与 self_correction 两个开关
  models/
    looped_bfs.py              单一模型类；latent 开关决定回传方式与 hidden 通道
    state_codec.py             离散 / 连续状态的编码与解码
    corruption.py              候选、共享污染随机数、B 离散替换、D 形状保持替换、统计
  data/
    manifest.json              原始固定数据的路径与 SHA256（只读引用，不复制、不覆盖）
    recovery_plan_n{32,64,128}.pt   四组共享的恢复评测计划（图、轮次、节点、类型、目标）
  scripts/
    train.py                   统一训练；loss 拆分记录；验证 loss + Semantic FS
    evaluate.py                Loop 0..T 轨迹、Exact / Semantic FS、转移指标
    recovery_eval.py           共享计划的恢复评测：教师状态注入与自然状态注入两种起点
    input_ablation.py          static_off / parent_read_off / restart 对照（参照 Phase6）
    queue.py                   GPU 调度：每个任务一张卡、显存上限、失败即停、DONE/FAILED 标记
    summarize.py               配对比较（A↔B、C↔D）与 2×2 交互项，按 seed 统计
  tests/
    test_equivalence.py        新代码加载旧 A(AL)、旧 phase2-D checkpoint，前向逐元素一致
    test_group_switches.py     A/C 不调用污染；B/D 调用；C/D 有跨轮梯度、A/B 没有
    test_corruption.py         B/D 同 seed 污染掩码一致；实际语义错误率；形状保持（熵不变）
    test_padding.py            padding 不影响 loss（沿用现有检查）
    test_recovery_plan.py      四组读取同一计划，哈希一致
  runs/{A,B,C,D}_seed{42,1234,2025}/
  reports/
```

`new/bfs/`、`new/runs/`、`new/reports/` 下的已有文件全部不动。

---

## 9. 统一评测协议

- 数据：沿用 `test_n32/64/128`（各 1024 张，seed 910003）与 `val_n128`，四组共享。
- 轨迹：保存 Loop 0 到 T（T = 12，并额外保存 n/2、n、2n 预算点）的解码 parent / reach 与置信度。
- 指标：Exact FS、Semantic FS（复用 Phase5 验证器）、逐轮节点准确率、pointer CE、reach BCE。
- 转移（以干预时刻为分母，空分母记为 NA）：Recovery Rate（无效 → 有效）、Semantic Retention（有效保持有效）、Regression Rate（有效 → 无效）、I→V、V→I、错误向 BFS 子节点传播。
- 恢复评测：预先生成共享计划，污染类型包括 pointer 错（保证非法）、reach 翻转、两者同时；注入起点分为教师状态与模型自然状态。A/B 写入 one-hot，C/D 使用形状保持替换，另附 one-hot 版本。
- 输入依赖：注入后关闭原始图输入通道（static_off），并与 restart 对照比较，判断恢复是否依赖重新读取输入。
- 统计：按图和 seed 汇总，不把节点当作独立样本；报告 A↔B、C↔D 的配对差，以及交互项 (D−C)−(B−A)。

---

## 10. 实施计划

**已确认的决策（2026-11-24）**
- Backbone：**两种容量都做**。4L/384/16 与 2L/256/16 各自构成一个完整的 2×2，共 2 × 4 组 × 3 seeds = **24 个 run**。容量作为独立的第三个因素单独报告；只在同一容量内做 A↔B、C↔D 配对与交互项比较。
- D 污染形式：**形状保持的概率互换**为主版本；one-hot 替换版 `D_onehot` 作为消融。
- 旧 run：**全部重训**。旧 A / AL / B / C / phase2-D 的 checkpoint 只用于等价性测试和回归参考，不与新结果混合汇总。

1. **确认决策**：已完成，见上。
2. **搭骨架与测试**（CPU）：建立第 8 节的目录；先写测试，包括新旧代码等价性测试。
3. **实现统一训练**：两个开关、共享污染随机数、拆分 loss、验证 loss 与 Semantic FS。
4. **CPU smoke**：四组各跑几十步；核对污染统计、梯度路径和配对掩码。
5. **GPU 预检**：每组 1 个 seed 跑 1 个 epoch，估算时间与显存。需要你批准后才会占用 GPU。
6. **正式训练**：2 种容量 × 4 组 × 3 seeds = 24 个 run。按现有耗时估计，4L/384 每个约 4 小时，2L/256 约 2.5 小时，合计约 80 GPU 小时；8 张卡并行时约 1 到 1.5 天。
7. **评测**：轨迹评测、共享计划恢复评测、输入消融。
8. **报告**：配对比较与交互项，并与旧 A/AL/B/C/phase2-D 结果对照作为回归参考（不混合汇总）。
9. **后续独立消融**（每次只加一个变量）：D_hidden（旧 C 噪声）、D_onehot、多步恢复监督、过程监督、A_free（离散自由递归 + straight-through，用来拆解训练方式的混杂）。
