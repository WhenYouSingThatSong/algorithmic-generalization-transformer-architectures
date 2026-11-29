# DFS 2×2 Self-Correction 实验：审计与方案（v1，待确认）

服务器路径：`/nfs-data/sdd/cuiyuehan/loop_self_correction/new/dfs_2x2_v1/`
（任务里写的 `C:\Users\lenovo\Documents\pku-self-correction` 是本地镜像；本次所有工作都在服务器上完成。）

状态：只完成了审计、设计、CPU 单元测试和小规模数据验证。**没有启动正式训练，没有占用 GPU，没有修改 `new/bfs/`、`new/runs/`、`new/reports/` 下任何文件。**

---

## 0. 结论摘要

1. **CLRS 有官方 DFS 实现**：`clrs/_src/algorithms/graphs.py::dfs`，spec 为 `SPECS['dfs']`，sampler 为 `DfsSampler`。本方案的所有标签都直接取自 CLRS sampler 的输出，没有自造标签。
2. **CLRS DFS 的轨迹长度恒等于 3n 个 hint**（3n−1 次转移），与图结构无关：n=32 为 95 次，n=64 为 191 次，n=128 为 383 次转移。BFS 只有 2–4 次。照搬 BFS 的“4 轮预算”毫无意义；DFS 的主预算就是 3n−1，它只由 n 决定，不需要逐样本的 oracle 长度。
3. **我写的独立转移函数逐字段复现了每一条 CLRS 轨迹**（7 种规模、稀疏和稠密图）。它只读取当前 hint 状态和邻接矩阵，这证明 CLRS 的 hint 状态满足 Markov 性，可以直接作为循环状态。相反，只用 pi 当状态时，97% 的 pi 状态都有多个不同的后继（与旧审计中“221 次冲突”的结论一致）。
4. **官方分布下 DFS 几乎是一条哈密顿路径**：有向 ER 图，p=0.5。n≥32 时 100% 只有一个根，树深约为 n−2，栈深约为 n。所以 DFS 是“一路深入再全部回溯”，而 BFS 是浅而宽。
5. **四组容量完全相同**：同一套模块，2L/256 时每组 2,526,226 个参数，4L/384 时每组 9,395,730 个参数，已用测试锁定。四组只在“回传方式”和“是否注入污染”两处不同。
6. **四组 rollout 策略和教师输入比例完全相同**（测试锁定）。B 和 D 在同一随机种子下得到逐元素相同的语义污染。
7. **小规模 CPU 可学习性检查暴露了一个必须先决定的问题**：lr 1e-3、不做梯度裁剪（BFS/论文对齐配置）时，凡是梯度穿过循环的配置都会在几百到一千多步内发散；加 `clip_grad_norm=1.0` 后可以稳定收敛。这属于超参数改动，需要你确认（见第 12 节）。
8. 还有另一个会话正在同一个 `new/` 下并行工作（`bfs_2x2_v1`、Insertion Sort 消融，并清空了 `new/logs/` 里的旧日志）。07:29 时它还改动过本目录的 `models/build_model.py` 和 `tests/test_model_parity.py`，内容与我的修改功能一致，我保留了，但正式训练前最好不要让两个会话同时写这个目录。

---

## 1. 环境与资源

| 项 | 实际情况 |
|---|---|
| Python 环境 | `/data2/cuiyuehan/venvs/clrs-new/bin/python`（torch 2.6.0+cu124，jax 0.4.38，numpy 1.26.4） |
| CLRS | `dm_clrs 2.0.3`，可编辑安装，指向 `/data/cuiyuehan/project/loop_self_correction/clrs`；与工作区里的 `clrs/` 拷贝逐文件一致 |
| 损坏的环境 | `/nfs-data/sdd/cuiyuehan/venvs/clrs-new` 缺少 `torch/lib` 和 clrs，不能用 |
| pytest | 不可用（离线）。改用自带的 `tests/run_tests.py`；测试文件同时兼容 pytest |
| 磁盘 | `/nfs-data/sdd` 只剩约 12 GB；`/data`、`/data1`、`/data2` 都剩不到 10 GB。DFS 数据采用压缩格式（见第 5 节） |
| GPU | 审计开始时 8 张 A100 空闲；后来其他用户启动了 8 进程的 Megatron 任务 |

---

## 2. CLRS 官方 DFS 审计

### 2.1 输入与图分布

- 来源：`DfsSampler._sample_data` → `_random_er_graph(nb_nodes=n, p=choice(p), directed=True, acyclic=False, weighted=False)`，默认 `p=(0.5,)`。
- **有向图**，每条边以 p 独立采样，**保留自环**（每图约 n/2 个）。输入 `adj = (A + I) != 0`，`pos = i/n`。
- CLRS-30 官方数据集（`dataset.py`）使用 sampler 默认参数，即 p=0.5。`examples/run.py` 的在线训练改用 p∈{0.1,…,0.9}，并对 `pos` 做随机化。实测 p 混合时 n=32 的单根比例为 93%，树深中位数 30，结构几乎相同（第 4 节）。
- 本方案使用 sampler 默认分布，与 BFS 实验和 CLRS-30 一致，并且没有为对齐 BFS 而修改 DFS 的分布。

### 2.2 遍历顺序

- 根的顺序：`for s in range(n)`，从小到大依次取第一个白色节点。
- 邻居顺序：按节点编号从小到大，取 u 的第一个白色出邻居。
- 自环从不改变 DFS（u 自身已是灰色）。
- 因此 CLRS 给出的是**唯一确定**的 DFS：节点编号顺序本身带有语义（BFS 没有这一点）。

### 2.3 状态字段与监督（全部来自 `SPECS['dfs']`）

| 字段 | CLRS 类型 | 含义 | 监督 | 解码 | 范围 |
|---|---|---|---|---|---|
| `pi_h` | node pointer | DFS 父指针；未访问节点指向自身 | 对 n 个节点做 CE | argmax | 所有节点、所有步 |
| `s_prev` | node pointer | 显式栈的链表指针：栈上节点等于 `pi`，其余指向自身 | CE | argmax | 同上 |
| `color` | node categorical(3) | 白 / 灰 / 黑 | 3 类 CE | argmax | 同上 |
| `d` | node scalar | 发现时间，0.01×tick，0 表示未发现 | MSE（tick 单位） | 四舍五入 | 同上 |
| `f` | node scalar | 完成时间 | MSE | 四舍五入 | 同上 |
| `s` | mask_one | 当前树的根 | 对节点做 CE | argmax | 每图一个 |
| `u` | mask_one | 当前正在处理的节点 | CE | argmax | 同上 |
| `v` | mask_one | 最近检查的邻居（只写不读，见 2.5） | CE（官方监督） | argmax | 同上；不计入 core 指标 |
| `s_last` | mask_one | 栈顶 | CE | argmax | 同上 |
| `time` | graph scalar | 全局时钟，恒等于 max(d, f) | MSE | 四舍五入 | 每图一个 |
| `pi`（output） | node pointer | 最终 DFS 森林，等于最后一个 `pi_h` | 由最后一步的 `pi_h` 评测 | — | — |

所有图在同一 n 下长度相同，所以时间维没有 padding，所有字段的所有步都是有效标签。tick 换算 `rint(x/0.01)` 已验证为精确整数（最大 tick 为 2n）。

### 2.4 逐步执行：四种事件

每个 hint 恰好由下面一种事件产生。阶段只靠 hint 本身就能判定：`color[u]` 为白 → ROOT_START；`s_last≠u` → PUSH_CHILD；`color[u]` 为黑 → FINISH；其余为 DISCOVER。

| 事件 | 字段变化 | 每图次数 |
|---|---|---|
| ROOT_START | `s=u=v=s_last=` 新根（仍为白色） | #根 |
| DISCOVER | `time+=1`；`d[u]=time`；`color[u]=灰`；对子节点而言 `u` 从父节点变为 `s_last` | n |
| PUSH_CHILD | u 的最小编号白色出邻居 w：`pi[w]=u`，`color[w]=灰`，`s_prev[w]=s_last`，`s_last=w`，`v=w`；`u` 仍为父节点 | n−#根 |
| FINISH | `color[u]=黑`；`time+=1`；`f[u]=time`；`v=n−1` | n |

总计 3n 个 hint，实测 n=2…128 全部成立。

**终止条件**：处于 FINISH 状态，`s_prev[u]==u`（根已完成），并且编号大于 `s` 的节点中没有白色节点。最后一个 hint 一定是最后一棵树的根完成。

### 2.5 实现细节与陷阱（必须照官方处理，否则会造出错误标签）

1. 节点在 PUSH 时就变成灰色，`d` 要到下一步 DISCOVER 才写入。因此存在“灰色但 d=0”的状态。
2. **出栈被推迟**：FINISH 那个 hint 中 `s_last` 仍是刚完成的节点；`s_prev` 复位和 `s_last` 下移出现在**下一个** hint 里（下一个 hint 是父节点的 PUSH 或 FINISH，或新根的 ROOT_START）。
3. FINISH 时 `v=n−1`：这是 Python `for v in range(n)` 循环变量的残留，不是算法语义。CLRS 从不读取 `v`；它保留在监督里（官方），但排除在 core / semantic 指标之外。
4. CLRS 的 `time` 用浮点累加 0.01，存在舍入误差；已统一换成整数 tick 并验证。
5. 初始 hint（hint 0）与输入无关：全白，`pi=s_prev=自身`，`d=f=0`，`s=u=v=s_last=0`，`time=0`。所以从 hint 0 开始自由评测不会泄露任何教师信息。

### 2.6 字段冗余（对纠错设计很关键）

在 3×1024 张审计图的每一个 hint 上，以下公式全部 100% 成立：

- `s_prev[i] = pi[i]`（i 为灰色或栈顶），否则 `= i`
- `time = max(d, f)`
- `color` 可由 `d`、`f` 加“待发现的栈顶”推出
- `u = pi[s_last]`（PUSH 状态）或 `= s_last`
- `v = n−1`（FINISH）；`v = u`（DISCOVER）

另外，`d`/`f` 合起来是 1…time 的一个排列，pi 可由区间嵌套推出。因此**单个字段被污染后，正确值原则上都能从其余状态唯一恢复**，Wrong→Correct 是可学习的目标，而不是不可能任务。

---

## 3. 现有代码复用性审计

| 组件 | 结论 | 原因 |
|---|---|---|
| `Simtransformer` 的 `TransformerEncoder` | **原样复用** | 输入 `[B, L, H]`，可选 mask；与图任务无关 |
| `bfs/configs/strict_unlocking_A`（2L/256/16）与 `_B`（4L/384/16） | 复制到 `configs/`，只改 `causal_attn=false` | 与 BFS 的处理相同 |
| `clrs_bfs_aligned.py` 的训练框架模式（固定数据、每 epoch 无放回打乱、记录 RNG 状态的 checkpoint、配置哈希、epoch 边界续训） | 复用模式，重新实现 | 原代码绑定 BFS 字段 |
| `run_bfs_aligned.py` 的 GPU 选择 / 队列 / DONE、FAILED 标记 | 复用模式 | — |
| `clrs_bfs_scale.unpack`、`Model`、pointer/reach 头 | **不复用** | 只有 pi/reach 两个字段，没有 color/d/f/栈 |
| `clrs_bfs_v2` 的 `teacher`/`candidates`/`discrete_noise`/`continuous_noise`/`recovery` | **不复用** | BFS 语义；旧 C 的“纠错”是 hidden 高斯噪声，不是语义污染 |
| BFS Phase5 语义验证器 | 不适用 | DFS 的合法性条件完全不同，已另行实现并测试 |
| 旧 DFS 适配器（`clrs_correct_dfs_*`） | **不复用** | `CLRS_AUDIT_AND_SCALE.md` 已记录其缺陷：只回传 pi、漏掉 color/栈/控制位置，旧 seed 42 因 OOM 还换过 batch size。旧代码已不在代码树中，日志在本次审计期间被另一会话清理，只剩 `logs/audit_old_clrs.json` |
| 并行进行的 `bfs_2x2_v1` | 对齐它已确认的决策，差异列为待确认项 | 跨任务对比要求协议一致 |

历史 BFS 中已知的混杂，本方案明确规避：B 用 4L/384、A/C 用 2L/256（容量不同）；A/B 用教师强制、C 用自由递归（训练方式不同）；C 的“纠错”是 hidden 高斯噪声（不是语义污染）；各组消耗的 RNG 不同（B/C 不能共享污染位置）；只有 last checkpoint。

---

## 4. DFS 轨迹统计（`reports/dfs_trace_audit.json`，每个规模 1024 张图，审计 seed 99xxxx，与正式数据不重叠）

| 指标 | n=32 | n=64 | n=128 |
|---|---|---|---|
| hint 数 / 转移数 | 96 / 95（恒定） | 192 / 191 | 384 / 383 |
| 根的数量 | 1.00（全部为 1） | 1.00 | 1.00 |
| DFS 树深（均值，p5–p100） | 29.9（28–31） | 61.9（60–63） | 125.9（124–127） |
| 最大栈深（均值） | 30.9 | 62.9 | 126.9 |
| 最大 tick | 64 | 128 | 256 |
| 阶段占比 ROOT / DISC / PUSH / FIN | 1.0% / 33.3% / 32.3% / 33.3% | 0.5% / 33.3% / 32.8% / 33.3% | 0.3% / 33.3% / 33.1% / 33.3% |
| 每次转移被改写的节点单元比例：pi / color / d / f | 1.0% / 2.1% / 1.1% / 1.1% | 0.5% / 1.0% / 0.5% / 0.5% | 0.26% / 0.52% / 0.26% / 0.26% |
| 只用 pi 当状态时，有多个后继的 pi 状态 | 1984 / 2048 | 4032 / 4096 | 8128 / 8192 |

CLRS `run.py` 的 p 混合分布（n=32/64/128）：单根比例 93% / 99% / 100%，树深均值 28.4 / 60.4 / 124.2。只有 p≤0.1 时才会出现明显的多根（p=0.05 时平均 9.7 个根）。

**对实验设计的含义**

- 监督极其稀疏：每一步只有约 1/n 的节点单元发生变化，其余全部是“原样复制”。单元准确率 99% 仍可能意味着整条轨迹全错，所以必须报告整图、整轨迹和逐步指标。
- 训练与测试之间的 OOD 差异（全部来自官方分布本身）：
  - 步数 95 → 191 / 383；
  - tick 数值 ≤64 → ≤128 / ≤256（标量外推）；
  - 栈深和树深都扩大 2× / 4×；
  - DeBERTa `relpos_win_size=64` 小于 n=128，超过 ±64 的相对距离会被截断；
  - `pos` 间距从 1/32 变为 1/128。
- 由于 n=128 的精确轨迹需要连续 383 步不出错，n=128 上的 Exact 指标很可能接近 0（BFS 审计第 6 项遇到过同样问题）。因此逐步曲线和 Semantic 指标是规模泛化的主要观测量。

---

## 5. 数据集方案

| split | n | 数量 | seed | 预计大小 |
|---|---|---|---|---|
| train_n32 | 32 | 50,000 | 720032 | ≈44 MB |
| val_n32（用于选择 checkpoint） | 32 | 1,000 | 820032 | ≈0.9 MB |
| val_n128（只监控） | 128 | 256 | 820128 | ≈1.8 MB |
| test_n32 / n64 / n128 | 32 / 64 / 128 | 各 1,024 | 920032 / 920064 / 920128 | ≈0.9 / 2.4 / 7.3 MB |

- seed 与 BFS（710003/810003/910003）以及审计 seed（99xxxx）都不重叠。四组和全部模型 seed 共享同一份数据。
- 生成方式：`clrs.build_sampler('dfs', num_samples=-1, track_max_steps=False)`，按 1000 张一块流式取出。测试已证明它与 `num_samples=count` 一次性预生成得到的图**逐元素相同**。
- 每个 split 保存为 `.npz`（压缩）加 `.json` 元数据：
  - 原始图 `A`、`pos`；
  - 完整 hint 轨迹（10 个字段，tick 整数化）；
  - 输出 `pi`、真实步数 `lengths`、派生阶段标签 `phase`；
  - seed、CLRS 版本、生成器源码 SHA256、文件 SHA256。
- **写盘前对每一张图做独立验证**：
  - 独立转移函数生成的轨迹逐字段等于 CLRS 轨迹；
  - 输出等于最后一个 hint；
  - 最终状态通过与遍历顺序无关的时间戳合法性检查和 parent 合法性检查。
  - 任何一张图失败，整个 split 都不写盘。
- 已有文件绝不覆盖（`FileExistsError`）。
- 小规模实测（`runs/smoke_data/`，seed 993xxx，与正式 seed 不重叠）：n=32 共 1000 张，14 秒，873 B/图；n=64 共 128 张，2.3 KB/图；n=128 共 64 张，7.1 KB/图，全部验证通过。50k 训练集预计单进程约 12 分钟。

---

## 6. 状态与监督设计（四组共用）

- **当前输入状态**：第 t 个 CLRS hint（全部 10 个字段），加上输入图（`A`、`pos`、出入度、自环标记）。
- **目标**：第 t+1 个 hint 的全部字段（逐字段损失见 2.3）。四组使用相同的 Ground Truth 和相同的基础损失：字段权重全为 1，所有节点、所有有效步取平均，tick 字段用 MSE。
- **当前执行阶段**：由 hint 派生（2.4），只用于按阶段拆分指标，不作为额外的监督项。
- **终止**：主评测预算固定为 3n−1 次转移，由 n 决定。额外循环只作为诊断（第 9 节）。
- **不直接监督任何 hidden 向量**，只监督 CLRS 定义的状态字段。

### 6.1 模型（`models/dfs_looped_model.py`，四组共用一个类）

每一步的计算：

1. 节点输入 = [图特征嵌入，循环状态 S，出邻居上的 S 均值，入邻居上的 S 均值]，经线性投影后进入 TransformerEncoder（非因果，DeBERTa 相对位置），输出 Z。
2. 输出头：
   - pointer（`pi_h`、`s_prev`）：双线性 q·k，再加上由 (A_ij, A_ji, I) 得到的边偏置；
   - `color`：3 类；
   - `d`/`f`：标量；
   - mask_one（`s`/`u`/`v`/`s_last`）：在节点上做 softmax；
   - `time`：对 Z 做均值池化后输出标量。
3. **StateEncoder**：把字段分布编码成每个节点的向量。输入包括 color 概率、d/f/time 标量、四个 mask 概率，以及 pointer 描述（指向自身的概率、目标节点 pos、相对 pos），末端接 LayerNorm。教师锚点也用它编码。
4. **回传方式（唯一的表示差异）**：

   | 回传 | 定义 |
   |---|---|
   | 离散（A/B） | argmax / 四舍五入后的字段 → StateEncoder；前向严格为 one-hot（测试锁定）；反向可选 straight-through 或不传梯度 |
   | 连续（C/D），`soft_fields_plus_hidden` | StateEncoder(softmax 概率 + 未取整标量) + HiddenInput(Z)，与 `bfs_2x2_v1` 一致 |
   | 连续（C/D），`latent_direct` | 直接回传 Z |

5. `HiddenInput` 在四组里都存在，所以参数清单逐张量相同：2L/256 时 2,526,226，4L/384 时 9,395,730。

### 6.2 rollout：教师锚定的 K 步窗口（建议方案，四组完全相同）

- 把 T−1 次转移按随机偏移切成长度不超过 K=8 的窗口（K 等于论文 `max_train_loop`）。每个窗口从**教师 hint** 出发（用 StateEncoder 编码，hidden=0），之后 K 步全部使用模型自己的回传。
- 每一次转移都被恰好一个窗口覆盖（测试锁定）。所有窗口并行组成一个批次。
- 教师输入比例对每组都是 1/8，每组自回传的步数也相同（测试锁定）。
- **为什么不直接照搬 `bfs_2x2_v1` 的“从 hint 0 全程自由递归”**：BFS 只有 2–4 步，而 DFS 有 95 步。训练早期模型一旦偏离轨迹，后面几十步的输入都已经偏离，目标却仍是教师的下一步，监督会自相矛盾。如果改成全程自由递归，会是另一套协议，需要你确认（第 12 节）。
- **代价**：训练时每段最多自回传 8 步，评测却要从 hint 0 连续自回传 95/191/383 步，存在长度差距，需要通过逐步曲线如实报告。

---

## 7. Self-Correction 设计（B 与 D）

- **位置与时机**：只作用在**教师锚点**上，即每个窗口的起点。B 和 D 由同一个随机数生成器决定污染，结果逐元素相同（测试锁定）。
- **语义表示**：污染发生在 CLRS 字段层面；两组都通过同一个 StateEncoder 把被污染的字段编码成回传向量。所以 D 收到的连续表示和 B 收到的离散表示，来自同一份语义错误，而不是在 hidden 上加高斯噪声。之后各自按自己的方式回传 K 步，污染会延续到模型自己修正为止。
- **候选单元（论文的 `last` 策略）**：产生该锚点 hint 的那次转移所写入的单元。
- **字段与错误类型**：

  | 错误类型 | 字段 |
  |---|---|
  | parent | `pi_h` |
  | stack | `s_prev`、`s_last` |
  | visit | `color` |
  | timestamp | `d`、`f`、`time` |
  | control | `u` |

  `v` 不参与污染：CLRS 从不读取它，污染它测不出任何恢复能力。
- **概率**：每个 batch 以 0.05 的概率启用（论文 `corruption_prob`），候选单元再以 0.5 的概率被选中（论文 `tokenwise_corruption_prob`）。
- **替换值**：在合法值域内均匀抽取，**允许抽到原值**（与论文一致）：pointer 和 mask 在 n 个节点中抽，color 在 3 类中抽，d/f 在 0…time 中抽，time 在 0…2n 中抽。
- **记录项**：
  - 计划污染率（0.025）、实际选中率、实际改变率；
  - 每个窗口步 k 上的四格转移：Correct→Correct（保持）、Correct→Wrong（退化）、Wrong→Correct（恢复）、Wrong→Wrong（持续）；
  - 以上全部按错误类型和阶段拆分；
  - 错误传播率：未被污染的单元在之后变错的比例。
- 训练目标仍是教师的 t+1…t+K hint，不加额外的损失项。“恢复”只是这一损失在被污染单元上的子集，单独记录。
- A 和 C 从不调用污染（测试锁定）。

---

## 8. 四组配置

| 项 | A | B | C | D |
|---|---|---|---|---|
| 状态回传 | 离散 | 离散 | 连续 | 连续 |
| 锚点污染 | 关 | 开 | 关 | 开（与 B 逐元素相同） |
| Backbone | 待定（2L/256 或 4L/384，或两者都做），四组相同 | 同 | 同 | 同 |
| 参数量 | 2,526,226（2L/256）/ 9,395,730（4L/384） | 同 | 同 | 同 |
| rollout | 锚定窗口 K=8 | 同 | 同 | 同 |
| 数据、损失、优化器 | AdamW lr 1e-3，wd 0.01，betas (0.9, 0.999)，无调度，bs 32，100 epochs，156,300 次更新，FP32，matmul medium，eager | 同 | 同 | 同 |
| seed | 42 / 1234 / 2025（每个 run 独立 shuffle 生成器） | 同 | 同 | 同 |
| 初始化 | 全新随机初始化，**不加载任何 BFS checkpoint** | 同 | 同 | 同 |

**与论文 / BFS 配置的冲突（只报告，未擅自修改）**

1. 论文 `causal_attn: true`；BFS 与 DFS 都设为 false（图节点没有因果顺序）。
2. 论文 `compile: true`；本方案使用 eager。
3. 论文是逐步教师强制（`use_teacher_pred_for_next_loop: true`）；本方案为了让连续组真正使用自己的状态，并保持四组一致，采用锚定窗口。
4. `relpos_win_size: 64` 小于 n=128 的节点数。
5. 论文和 BFS aligned 都不做梯度裁剪；CPU 检查显示不裁剪时会发散（第 11 节）。
6. 历史 BFS 只选 last epoch；本任务要求按 validation 选 best，同时保留 last。

---

## 9. 评测方案

所有评测都**从 hint 0 自由运行**，hint 0 之后不再输入任何教师状态。主预算为 3n−1 步。

### 9.1 Exact（与 CLRS 确定性轨迹比较）

- Parent Exact：节点级 / 整图级。
- Discovery、Finish Time Accuracy：tick 精确匹配。
- 各字段逐步准确率（10 个字段）。
- Exact Trace：全部 core 字段在全部 3n−1 步上都正确。
- Fully Solved：终态的 core 字段全部精确。
- `v` 单独报告。

### 9.2 Semantic（`data/dfs_semantics.py`，与遍历顺序无关）

- **时间戳合法性**（6 项）：d/f 构成 1…2n 的排列；d<f；括号嵌套；父边存在于图中；父节点是紧邻的外层区间；对每条边 u→v 有 d[v]<f[u]（白路径条件）。
- **parent 合法性**：存在某个根顺序和邻居顺序，能产生这个森林。判定方法：森林结构 + 树边存在 + 兄弟顺序约束图无环。**已在 n=4 的随机图上与穷举全部根顺序和邻居顺序的结果逐一比对，完全一致。**
- **完整性**：所有节点为黑色，d/f 全部赋值。
- **中间状态合法性**（8 项谓词）：白色节点未被触碰；灰色节点未完成；黑色节点已完成；栈是一条链；栈与灰色节点集合一致；tick 不重复；time 等于最新 tick；`u` 在栈上。全部 CLRS hint 都通过。
- 采用其他合法顺序的 DFS 不会被判为错误：Exact 和 Semantic 分开报告。

### 9.3 Self-Correction

**(a) 训练窗口统计**：第 7 节的记录项，每个 epoch 汇总一次。

**(b) 共享干预计划**：预先为四组生成同一份计划（图、步 t、字段、目标值，覆盖多个 t∈{n/2, n, 2n, …} 和全部错误类型）。在自由 rollout 的第 t 步，把模型状态替换为 StateEncoder(**被污染的教师状态**)，并和“替换为未污染教师状态”的对照比较。四组收到的输入向量完全相同。报告：

- Recovery Rate（Wrong→Correct，按 1…k 步计）；
- Semantic Retention；
- Regression Rate；
- Invalid→Valid、Valid→Invalid（用中间状态谓词判定）；
- 最终 Exact 和 Semantic。

**(c) 自然错误**：不注入污染，统计自由 rollout 中每个字段的逐步四格转移矩阵，以及自然出现的错误之后是否自行恢复。

**(d) 上游→下游**：

- 第一个出错节点的 DFS 子树和后续发现的节点中，之后变错的比例，与非后代节点比较；
- 干预节点对后代节点的影响。

**(e) 可选**：对模型自身状态做污染（离散组可以直接改写；连续组需要“字段差值写入”，作为次要协议并单独标注）。

### 9.4 循环次数与 OOD

- 主预算：3n−1 = 95 / 191 / 383。
- 逐步曲线：保存每一步的字段准确率；n=128 的完整轨迹只保存抽样子集，以节省磁盘。
- 额外循环诊断：3n−1+{1, 8, n}。训练中没有终态吸收样本，因此额外循环下的退化是预期中的诊断结果，不能当作主结果。
- 规模泛化：n=64 / n=128 的 Exact、Semantic 和逐步曲线，以及按阶段、按栈深分桶的准确率。

统计口径：按图和 seed 汇总，不把节点当作独立样本。报告 A↔B、C↔D 的配对差和交互项 (D−C)−(B−A)，给出均值和样本标准差（3 个 seed）。

---

## 10. 日志与 checkpoint

每个 run 目录为 `runs/<backbone>_<group>_seed<seed>/`，包含：

- `config.json`：完整配置，加上源码、数据和配置文件的 SHA256；续训时如果配置不一致则拒绝。
- `train_log.jsonl`：每 100 次更新一条，内容为总损失、各字段损失、梯度范数（裁剪前）、学习率；B/D 另含污染统计。
- `epoch_log.jsonl`：
  - train loss / acc（逐字段）；
  - val loss / acc（锚定窗口口径）；
  - val_n32 的自由 rollout 指标（final core exact、Exact Trace、Semantic、关键步的逐步曲线）；
  - val_n128 的监控指标；
  - 梯度范数的均值和最大值；
  - B/D 的恢复四格统计。
- `best.pt`：按 val_n32 的 final core exact 选择，用 val 窗口损失打破平局；不使用任何 test 信息。
- `last.pt`：包含 optimizer、shuffle 生成器、torch/CUDA RNG 和更新计数，可以在 epoch 边界续训。
- `DONE` / `FAILED`；评测输出 `evaluation_{best,last}.json`。

---

## 11. 已完成的验证

### 11.1 CPU 单元测试

运行 `python tests/run_tests.py`，**23/23 通过**：

| 测试文件 | 内容 |
|---|---|
| `test_reference_vs_clrs.py` | 独立实现与 CLRS 逐字段一致（n=2…64，稠密图和稀疏多根图）；每个 hint 一步到达下一个 hint，终态返回 None；长度为 3n；输出等于最后一个 hint；初态与输入无关；阶段计数；流式生成等于预生成 |
| `test_semantics.py` | 任意顺序的 DFS 都合法；CLRS 终态合法；全部 hint 满足中间状态谓词；parent 判定与穷举结果一致；能拒绝环、非边、冲突的兄弟顺序、冲突的根顺序、交换后的完成时间 |
| `test_model_parity.py` | 四组参数逐张量相同；离散组前向严格为 categorical；梯度路径（离散组 none 时无梯度、ST 时有梯度，连续组两种模式都有）；窗口覆盖每次转移恰好一次；四组 rollout 统计相同；B/D 污染逐元素相同；A/C 从不污染；n=64/128 可以前向 |

### 11.2 数据验证

- 三个 smoke split 全部通过逐图验证。
- 审计统计见第 4 节。

### 11.3 小规模可学习性检查（`scripts/tiny_overfit_check.py`）

设置：n=6，8 张图，同一份数据反复训练 1500 次更新，CPU。这不是实验结果，只用来检查方案能否学起来。

“最终窗口损失”指最后一次更新的 K=8 窗口损失。最后三列是在训练图上从 hint 0 自由 rollout 的结果，分别为 core 末状态全对、core 全轨迹全对、末状态 pi 全对的图的比例（8 张图）。

| 日志 | 组 | 回传 / 离散梯度 | 裁剪 | 更新数 | 最终窗口损失 | core 末状态 | core 轨迹 | pi |
|---|---|---|---|---|---|---|---|---|
| `ln_A` | A | 不传梯度 | 无 | 400 | 0.085 | 0.75 | 0.625 | 1.0 |
| `ln_C` | C | latent_direct | 无 | 400 | 1.73 | 0 | 0 | 1.0 |
| `ln_D` | D | latent_direct | 无 | 400 | 4.55 | 0 | 0 | 0.625 |
| `ln_1500_A` / `diag_A` | A | 不传梯度 | 无 | 1500 | 11.10（约 1350 步尖峰） | 0 | 0 | 0 |
| `ln_1500_C` | C | latent_direct | 无 | 1500 | 1.53 | 0 | 0 | 1.0 |
| `ln_1500_D` | D | latent_direct | 无 | 1500 | 6.88 | 0 | 0 | 0.125 |
| `st_A` | A | straight-through | 无 | 1500 | 41.37（发散） | 0 | 0 | 0 |
| `soft_C` | C | soft_fields_plus_hidden | 无 | 1500 | 14.97 | 0 | 0 | 0.125 |
| `soft_D` | D | soft_fields_plus_hidden | 无 | 1500 | 5.04 | 0 | 0 | 0.125 |
| `st_clip_A` | A | straight-through | 1.0 | 1500 | 0.013 | 0.375 | 0.375 | 1.0 |
| `clip_st_B` | B | straight-through | 1.0 | 1500 | 1.05（梯度范数常达 10³） | 0 | 0 | 0.25 |
| `clip_soft_C` | C | soft_fields_plus_hidden | 1.0 | 1500 | 7.96（1400 步时 0.013，末尾尖峰） | 0 | 0 | 0.25 |
| `clip_soft_D` | D | soft_fields_plus_hidden | 1.0 | 1500 | 0.028 | 0.125 | 0 | 1.0 |
| `clip_latent_C` | C | latent_direct | 1.0 | 1500 | 0.064 | 1.0 | 0.75 | 1.0 |

**结论**：

- 在 lr 1e-3、不裁剪的设置下，凡是梯度穿过循环的配置（straight-through 离散、两种连续回传）都会出现损失尖峰甚至发散。
- 即使梯度不穿过循环（离散组、不传梯度），A 在 1350 步附近也出现了全字段同时回到初始化水平的尖峰（`runs/tiny_checks/diag_A.log`）。
- 加上 `clip_grad_norm=1.0` 后，A、D（soft）、C（latent_direct）都能把窗口损失压到 0.1 以下。
- 但裁剪并不足以完全解决问题：
  - `clip_soft_C` 在 1400 步时损失已到 0.013，最后仍出现一次尖峰。
  - `clip_st_B` 的梯度范数长期在 10²–10³，损失始终没有收敛到 1 以下。
  - 这说明 lr 1e-3 对这种循环结构偏大。可能需要再加 warmup、降低 lr，或者两者都做。
- 窗口损失低不等于自由 rollout 正确：`clip_soft_D` 窗口损失 0.028，但 core 轨迹全对的比例为 0。这再次说明正式评估必须使用完整的自由 rollout 指标。

正式训练前，需要在“保持论文配置不裁剪”和“加裁剪（以及是否加 warmup、降低 lr）”之间做出选择，并在 GPU 上做 1 个 epoch 的预检。

---

## 12. 需要你确认的决策

1. **Backbone**：只做 2L/256（12 个 run）；只做 4L/384（12 个 run）；或者与 `bfs_2x2_v1` 一样两种都做（24 个 run）。
2. **rollout**：教师锚定 K=8 窗口（建议）；或者与 `bfs_2x2_v1` 一样从 hint 0 全程自由递归（95 步 BPTT）。
3. **连续回传**：`soft_fields_plus_hidden`（与 `bfs_2x2_v1` 一致）；或者 `latent_direct`（字面意义上的“连续潜在状态直接反馈”）。
4. **离散梯度**：straight-through（与 `bfs_2x2_v1` 一致）；或者不传梯度（与论文的教师解码 detach 更接近）。
5. **梯度裁剪**：保持不裁剪（论文 / BFS aligned）；或者 `clip_grad_norm=1.0`，四组统一，作为偏离论文的记录项。
6. **checkpoint 选择用的 validation**：val_n32（建议，n=128 上的 Exact 很可能为 0，没有区分度）；或者沿用 BFS 的 val_n128。
7. 图分布：sampler 默认 p=0.5（建议，与 CLRS-30 和 BFS 一致）；或者 `run.py` 的 p 混合。
8. `v` 字段：保留在损失中（官方），但排除在 core 指标之外（建议）；或者从损失中去掉。

---

## 13. 代码修改计划（全部位于 `new/dfs_2x2_v1/`）

**已完成**

| 位置 | 文件 |
|---|---|
| `data/` | `dfs_fields.py`、`clrs_dfs_extract.py`、`dfs_reference.py`、`dfs_semantics.py`、`build_dfs_dataset.py`、`dfs_torch_data.py` |
| `models/` | `dfs_state.py`、`dfs_looped_model.py`、`dfs_corruption.py`、`dfs_rollout.py`、`dfs_evaluation.py`（最小版）、`build_model.py` |
| `scripts/` | `audit_dfs_trace.py`、`tiny_overfit_check.py` |
| `tests/` | `run_tests.py` 和 3 个测试文件 |
| `configs/` | 草案 |

**确认后再做**

1. `scripts/build_splits.py`：按 `data_config.yaml` 生成 6 个 split，并写入 manifest（含 SHA256）。
2. `scripts/train.py`：epoch 循环、日志、validation、best/last checkpoint、续训、四组配置契约检查（只允许两个开关不同）。
3. `models/dfs_evaluation.py` 扩展：Semantic 指标、逐步四格转移、按阶段 / 栈深分桶、额外循环。
4. `scripts/recovery_eval.py`：共享干预计划、教师状态替换和对照、上游→下游分析。
5. `scripts/queue.py`：每个任务一张 GPU、显存上限、失败即停、DONE/FAILED 标记。
6. `scripts/summarize.py`：配对差、交互项、按 seed 统计。
7. 新增测试：评测指标在构造好的预测上的正确性、续训一致性、配置契约。
8. **GPU 预检**（需批准）：每组 1 个 seed 跑 1 个 epoch，测时间和显存，然后再估算总耗时。

**粗略算力估计**（待 GPU 预检校正）：每次更新是 8 个串行步，每步处理约 1.2 万个 token。BFS aligned 的 2L/256 每个 run 约 2.5–2.9 小时；DFS 的 2L/256 每个 run 估计 6–12 小时，4L/384 约为其 1.5–2 倍。12 个 run 约 70–150 GPU 小时，24 个 run 约 180–370 GPU 小时。磁盘方面，数据约 60 MB，每个 checkpoint 约 30 MB（4L/384 约 110 MB），best+last 共计 0.7–2.7 GB，`/nfs-data/sdd` 的剩余空间够用，但余量不大。
