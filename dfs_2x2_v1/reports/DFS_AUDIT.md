# DFS 2×2 Self-Correction：只读审计与实验设计

审计日期：2026-11-24。本阶段只读：未修改任何已有代码、配置、数据或 checkpoint，未占用 GPU，未启动训练。

---

## 0. 结论摘要

1. **目录状态**：任务中的 `new/` 目录已不存在。它的内容已经整体并入 git 仓库 `algorithmic-generalization-transformer-architectures/`（`bfs/`、`bfs_2x2_v1/`、`runs/`、`reports/`、`dfs_2x2_v1/` 都在仓库根目录下，git 显示为未跟踪）。下文的 `new/` 一律指这个仓库根目录。
2. **已有的 DFS 实现只有一套**：`dfs_2x2_v1/` 下由上一轮审计写的代码（data/models/scripts/tests 共 20 个文件）。仓库其他位置没有 DFS 代码；旧的 `clrs_correct_dfs_*` 适配器已经不在代码树中。**没有任何 DFS checkpoint**，也没有正在运行的 DFS 任务。
3. **已有 DFS 训练协议不是 free-running**：`run_windows` 每 8 步从教师状态重新开始（教师锚定窗口）。`run_free_rollout` 只用于评测（`no_grad`）。**仓库中不存在 DFS 的完整 free-running 训练实现。** 本任务要求四组统一使用 free-running，所以训练循环需要新写。
4. **CLRS DFS 完整保存了中间状态**：每个 hint 有 10 个字段（父指针、显式栈、颜色、发现/完成时间、根、当前节点、邻居、栈顶、全局时钟）。轨迹长度恒为 3n 个 hint，与图结构无关。这个状态满足 Markov 性，并且字段之间高度冗余，所以任何单字段错误原则上都能从其余字段唯一恢复。
5. **CLRS 没有终止标志，也没有显式的"回溯阶段"标签。** 回溯只体现为 `s_prev`/`s_last` 的出栈与 `color` 变黑。终止由 n 唯一决定：第 3n−1 次转移之后结束。阶段标签（ROOT/DISCOVER/PUSH/FINISH）可以从 hint 本身无歧义地推出，只用于分层统计，**不作为监督目标**。
6. **训练成本是关键风险**：DFS 每次更新需要 95 步 BPTT，而 BFS 只有约 3 步。实测激活内存约 11 GB（2L/256）和 27 GB（4L/384）。按 BFS 实测速度外推，2L/256 每个 run 约 80 小时，4L/384 每个 run 约 130 小时，24 个 run 合计约 2,600 GPU 小时（第 11 节）。这一点需要你在 GPU 预检前知悉。
7. **按 BFS YAML 不做梯度裁剪存在发散风险**：上一轮小规模 CPU 检查中，lr 1e-3、不裁剪时，梯度穿过循环的配置都出现了尖峰或发散。本设计照 BFS YAML 保持不裁剪，只把它列为待预检确认的风险，不擅自修改。
8. **没有阻断 CPU 实现的关键缺口。** 我会在 `dfs_2x2_v1/` 中**只新增文件**（`core/`、新脚本、新测试、`smoke/`、`precheck/`），不修改上一轮已有的文件。

---

## 1. 现有 DFS 代码结构

所有文件都位于 `dfs_2x2_v1/`，均为上一轮审计的产物，没有其他会话在写这个目录（最近一次写入是 08:09 的报告）。

| 目录 | 文件 | 作用 | 本次处理 |
|---|---|---|---|
| `data/` | `dfs_fields.py` | 字段常量、`DfsState`、`Phase`、hint 0 | 只读复用 |
| | `dfs_reference.py` | 独立 DFS 转移函数，逐字段复现 CLRS | 只读复用 |
| | `clrs_dfs_extract.py` | CLRS sampler → 整数数组（tick 化） | 只读复用 |
| | `dfs_semantics.py` | 与遍历顺序无关的时间戳 / parent 合法性，中间状态 8 项谓词 | 只读复用 |
| | `build_dfs_dataset.py` | 生成并逐图验证一个 split（拒绝覆盖） | 只读复用 |
| | `dfs_torch_data.py` | 读取 `.npz` | 只读复用 |
| `models/` | `dfs_state.py` | `FieldState`、教师切片、逐字段损失 | 只读复用 |
| | `dfs_looped_model.py` | 四组共用模型 `DfsLoopedModel` | 只读复用 |
| | `build_model.py` | 按 group 构建模型 | 不用（新的 contract 负责构建） |
| | `dfs_corruption.py` | 对**教师锚点**的污染 | 不用（free-running 需要对模型自身状态污染） |
| | `dfs_rollout.py` | 教师锚定 K=8 窗口 | 不用 |
| | `dfs_evaluation.py` | 最小版自由 rollout 评测 | 不用（重写为完整评测） |
| `scripts/` | `audit_dfs_trace.py`、`tiny_overfit_check.py` | 轨迹统计、小规模可学习性 | 保留 |
| `tests/` | 3 个测试文件、`run_tests.py` | 23 个测试，全部通过 | 保留，并纳入新的测试入口 |
| `configs/` | `model_config.yaml`、`train_config.yaml`、`data_config.yaml` | 上一轮的草案 | **被新配置取代**，不删除 |
| `runs/` | `smoke_data/`（3 个小 split）、`tiny_checks/`（日志） | — | 保留 |

现有产物：没有正式数据集，没有 checkpoint，`runs/tiny_checks` 只有日志。

---

## 2. 当前 DFS 的真实训练协议（逐项核实）

| 问题 | 结论 | 依据 |
|---|---|---|
| `run_windows` 是否每 8 步重新使用教师状态 | **是**。T−1 次转移被切成长度不超过 8 的窗口，每个窗口从 `encode_anchor(教师 hint)` 开始，hidden 为 0 | `models/dfs_rollout.py::run_windows`、`plan_windows` |
| `run_free_rollout` 是否只用于评测 | **是**。带 `@torch.no_grad()`，调用 `model.eval()`，从 hint 0 开始，之后不再读取教师状态 | `models/dfs_evaluation.py` |
| 是否存在完整 free-running 训练 | **不存在** | 全仓库检索 |
| 是否保存完整中间状态 | **是**。数据格式保存全部 3n 个 hint 的 10 个字段、输出 `pi`、推导的阶段标签；每张图写盘前都逐字段验证 | `data/build_dfs_dataset.py` |
| 模型是否使用栈、父节点、颜色、时间 | **是**。`StateEncoder` 读入 color、d/f/time、四个 mask_one（s/u/v/s_last）以及两个指针（pi_h、s_prev）的描述 | `models/dfs_looped_model.py::build_state_features` |
| 是否有终止状态 / 回溯状态的显式监督 | **没有**，CLRS 也不提供。终止由 3n 决定；回溯体现为 `s_prev`、`s_last`、`color` 的变化，这些字段本身都受监督 | 第 4 节 |
| 训练损失 | 每步所有 10 个字段：指针 / color / mask_one 用 CE，d/f/time 用 tick 单位的 MSE，权重全为 1 | `models/dfs_state.py::compute_field_losses` |
| 验证 / 测试 | 只有最小版：逐步字段准确率、core 轨迹全对、终态全对。没有语义指标、没有恢复评测、没有 validation 循环 | — |

上一轮的小规模检查（n=6，8 张图）使用的是锚定窗口，不能代表 free-running 的训练动态。

---

## 3. 当前 DFS 的模型结构（`DfsLoopedModel`，四组共用）

每一步：

1. 节点输入 = [图特征嵌入，循环状态 R，出邻居上 R 的均值，入邻居上 R 的均值]，经过 `input_projection (4H→H)` 后进入 `TransformerEncoder`（Simtransformer，非因果，DeBERTa 相对位置），得到 Z。
2. 输出头：
   - `pi_h`、`s_prev`：双线性 q·k 打分，加上由 (A, Aᵀ, I) 得到的边偏置；
   - `color`：3 类；
   - `d`、`f`：标量；
   - `s`、`u`、`v`、`s_last`：在节点维度上做 softmax；
   - `time`：Z 均值池化后输出标量。
3. 回传（唯一的表示差异）：
   - 离散：各字段 argmax / 四舍五入 → `StateEncoder`；前向严格为 one-hot；
   - 连续（`soft_fields_plus_hidden`）：`StateEncoder(softmax 概率 + 未取整标量) + hidden_input(Z)`。
4. `hidden_input` 在四组中都存在，参数清单逐张量相同：2L/256 时 2,526,226 个参数，4L/384 时 9,395,730 个参数。

图输入：`A`（含自环）、`pos = i/n`、出入度 / n、自环标记。模型**全新随机初始化**，不加载任何 BFS checkpoint（结构也不兼容）。

---

## 4. CLRS DFS 数据和 annotation

### 4.1 来源

- 算法：`clrs/_src/algorithms/graphs.py::dfs`（第 52–167 行）。
- 规格：`clrs/_src/specs.py` 中的 `SPECS['dfs']`（第 275 行起）。
- 采样：`DfsSampler._sample_data`（`samplers.py` 第 468 行），有向 Erdős–Rényi 图，默认 p=0.5，`acyclic=False`，**保留自环**。

### 4.2 字段

| 字段 | Stage / Location / Type | 含义 | 值域 |
|---|---|---|---|
| `pos` | input / node / scalar | i/n | — |
| `A`、`adj` | input / edge | 邻接矩阵（含自环） | — |
| `pi_h` | hint / node / pointer | DFS 父指针，未访问节点指向自身 | n |
| `color` | hint / node / categorical | 0 白，1 灰，2 黑 | 3 |
| `d`、`f` | hint / node / scalar | 发现、完成时间，0.01×tick，0 表示未赋值 | tick 0…2n |
| `s_prev` | hint / node / pointer | 显式栈的链表指针，栈上节点指向下一层，其余指向自身 | n |
| `s` | hint / node / mask_one | 当前树的根 | n |
| `u` | hint / node / mask_one | 当前处理的节点 | n |
| `v` | hint / node / mask_one | 最近检查的邻居（Python 循环变量的残留） | n |
| `s_last` | hint / node / mask_one | 栈顶 | n |
| `time` | hint / graph / scalar | 全局时钟 | tick 0…2n |
| `pi` | output / node / pointer | 最终 DFS 森林，等于最后一个 `pi_h` | n |

遍历顺序：根按编号从小到大选取第一个白色节点；邻居按编号从小到大取第一个白色出邻居。因此 CLRS 给出的是**唯一确定**的 DFS。

### 4.3 统计（审计 seed 99xxxx，每个规模 1024 张图，见 `reports/dfs_trace_audit.json`）

| 指标 | n=32 | n=64 | n=128 |
|---|---|---|---|
| hint 数 / 转移数 | 96 / 95（恒定） | 192 / 191 | 384 / 383 |
| 根的数量 | 1.00 | 1.00 | 1.00 |
| 树深均值 | 29.9 | 61.9 | 125.9 |
| 最大栈深均值 | 30.9 | 62.9 | 126.9 |
| 每次转移被改写的节点单元比例（pi / color / d / f） | 1.0% / 2.1% / 1.1% / 1.1% | 0.5% / 1.0% / 0.5% / 0.5% | 0.26% / 0.52% / 0.26% / 0.26% |

p=0.5 时 DFS 几乎是一条哈密顿路径："一路深入，再整段回溯"。因此按"分支数"分层时样本会很不均衡（第 9.4 节如实报告）。

---

## 5. DFS 完整状态转移设计

### 5.1 四种事件

每个 hint h_{t+1} 由下面恰好一种事件从 h_t 产生。

| 事件 | 触发条件（CLRS 源码） | 字段变化 |
|---|---|---|
| **ROOT_START** | 上一棵树的根已完成（或 t=0），按编号取下一个白色节点 r | `s=u=v=s_last=r`；r 仍为白色；其他字段不变 |
| **DISCOVER（递归深入）** | `u := s_last`，且 `color[u]==白` 或 `d[u]==0` | `time += 1`；`d[u] = time`；`color[u] = 灰`；`u = s_last` |
| **PUSH_CHILD（选择分支）** | u 存在白色出邻居；取编号最小的 w | `pi[w]=u`；`color[w]=灰`；`s_prev[w]=s_last`；`s_last=w`；`v=w`；u 不变 |
| **FINISH** | u 没有白色出邻居，且 `s_last == u` | `color[u]=黑`；`time += 1`；`f[u]=time`；`v = n−1` |

**回溯（出栈）不是单独的 hint**：非根节点 FINISH 之后，下一个 hint（父节点的 PUSH 或 FINISH）里同时包含出栈：`s_prev[旧栈顶]=自身`，`s_last = 父节点`，`u = 父节点`。

后继关系：PUSH → DISCOVER；DISCOVER → PUSH 或 FINISH；非根 FINISH → (出栈 +) PUSH 或 FINISH；根 FINISH → ROOT_START 或终止。

### 5.2 状态转移表（每列表示该事件产生的 hint 相对于上一个 hint 的变化）

| 字段 | ROOT_START | DISCOVER | PUSH_CHILD | FINISH | 出栈（附加在 FINISH 之后的下一个 hint 上） |
|---|---|---|---|---|---|
| `pi_h` | — | — | `pi[w]=u` | — | — |
| `color` | — | `color[u]=灰` | `color[w]=灰` | `color[u]=黑` | — |
| `d` | — | `d[u]=time` | — | — | — |
| `f` | — | — | — | `f[u]=time` | — |
| `s_prev` | — | — | `s_prev[w]=s_last` | — | `s_prev[child]=child` |
| `s` | `=r` | — | — | — | — |
| `u` | `=r` | `=s_last` | — | — | `=parent` |
| `v` | `=r` | — | `=w` | `=n−1` | — |
| `s_last` | `=r` | — | `=w` | — | `=parent` |
| `time` | — | `+1` | — | `+1` | — |

### 5.3 终止与吸收

- **终止**：最后一个 hint 是最后一棵树的根完成，此时 `s_prev[u]==u`，且 s 之后没有白色节点。CLRS 不再输出 hint，输出 `pi = pi_h(最后)`。
- **步数**：每张图恰好 3n 个 hint（#根 + n 次 DISCOVER + (n−#根) 次 PUSH + n 次 FINISH），已在 n=2…128 上全部验证。**同一 n 下的 batch 没有 padding**，训练不需要吸收状态。
- **合法终态**（与遍历顺序无关）：全部节点为黑色；d/f 构成 1…2n 的排列；括号嵌套；父节点是紧邻的外层区间且父边存在于图中；对每条边 u→v 有 d[v] < f[u]；`s_prev` 为恒等映射；parent 森林能由某种根顺序和邻居顺序产生。
- **吸收状态的处理**：主评测预算固定为 3n−1 次转移，只由 n 决定，不是逐样本的 oracle 深度。额外循环（3n−1 之后再跑 1、8、n 步）只作为诊断，此时的参考值定义为最后一个 hint（DFS 已完成，最终状态应当保持不变）。这是评测定义，**不是 CLRS 标签，也不进入训练**。BFS 因为同一 batch 内图的深度不同而使用"吸收最后一个有效 hint"；DFS 在同一 n 下长度恒定，没有这个需要，这一点列为与 BFS 的协议差异。

### 5.4 角色划分

| 类别 | 内容 |
|---|---|
| 模型输入（静态，每步都读） | `A`、`pos`、出入度、自环标记、边特征 (A, Aᵀ, I) |
| 初始循环状态 | hint 0（只由 n 决定：全白，`pi=s_prev=自身`，d=f=0，`s=u=v=s_last=0`，time=0），连续组的 hidden 为 0 |
| 跨轮反馈 | 全部 10 个字段（离散：one-hot / 整数；连续：概率 / 未取整标量），连续组另加 hidden Z |
| 模型输出 | 每步 10 个字段的 logits / 标量 |
| 监督 | 每步全部 10 个字段，目标为教师 h_{t+1} |
| 辅助信息（只用于分层，不监督） | 阶段标签、栈深、树深、待回溯长度、分支数 |
| 最终答案 | `pi` = 最后一步的 `pi_h`，不单独加损失（避免双重计权；BFS 也是由最后的 parent 评测） |

`v` 是 CLRS 的真实标签，所以保留在监督中；但 CLRS 从不读取它，FINISH 时恒为 n−1，所以排除在 core 指标与污染之外。

### 5.5 字段冗余（对纠错可行性很关键）

在 3×1024 张审计图的每个 hint 上，以下关系 100% 成立：

- 栈上节点的 `s_prev[i] = pi[i]`，其余节点 `s_prev[i] = i`；
- `time = max(d, f)`；
- `color` 可由 d、f 与"刚入栈但还没被发现的栈顶"推出；
- `u = s_last`，或在 PUSH 之后 `u = pi[s_last]`；
- `s` 是栈链的底部；
- `d`/`f` 合起来是 1…time 的一个排列，`pi` 可以由区间嵌套推出。

因此，任意单个字段被污染后，正确值都能从其余字段唯一推出，"错误 → 正确"是可学习的目标，而不是不可能任务。

---

## 6. 四组 2×2 配置

| 项 | A | B | C | D |
|---|---|---|---|---|
| latent | discrete | discrete | continuous | continuous |
| self_correction | off | on | off | on |
| 回传 | 精确 one-hot / 整数前向，straight-through 反向；hidden 置 0 | 同 A | softmax 概率 + 未取整标量 + `hidden_input(Z)` | 同 C |
| rollout | 从 hint 0 开始 free-running，3n−1 步，完整 BPTT | 同 | 同 | 同 |
| 污染 | 无 | 共享计划（第 8 节） | 无 | 与 B 相同的计划、节点、字段、目标、时机 |
| Backbone | 2L/256/16 与 4L/384/16 两种，从 `bfs_2x2_v1/configs/backbone_*.yaml` 原样复制 | 同 | 同 | 同 |
| 数据 / 优化器 / 损失 / seed / 选择规则 | 完全相同（第 10 节） | 同 | 同 | 同 |

配置文件组织与 BFS 相同：`configs/train_base.yaml` 是共享契约，`configs/groups/{A,B,C,D}.yaml` 只允许写 `group`、`latent`、`self_correction`，`core/contract.py` 断言任意两组的配置只在这三个键上不同，两种容量只在 `backbone.*` 上不同。

`train_base.yaml` 不手写：由 `scripts/derive_config.py` 读取 BFS 的 `train_base.yaml`，原样继承 optimization 等共享项，只替换 DFS 必须不同的部分，并输出逐键差异表（`reports/config_diff_vs_bfs.json`）。

---

## 7. 监督目标与损失

记 T = 3n 为 hint 数，h_t 为教师第 t 个 hint，S_t 为第 t 步进入模型的循环状态（S_0 = hint 0 的编码），G 为图输入。第 t 步（t = 0…T−2）：

\[ (\ell_{t+1}, Z_{t+1}) = f_\theta(S_t, G), \qquad S_{t+1} = \mathrm{feedback}(\ell_{t+1}, Z_{t+1}) \]

对一张图，各字段损失如下（i 遍历节点）：

- 指针 p ∈ {`pi_h`, `s_prev`}：\( L_p = \frac{1}{n}\sum_i \mathrm{CE}\big(\mathrm{softmax}_j\,\ell^{p}_{t+1}[i,j],\ h^{p}_{t+1}[i]\big) \)
- 颜色：\( L_{c} = \frac{1}{n}\sum_i \mathrm{CE}\big(\ell^{c}_{t+1}[i,:],\ h^{c}_{t+1}[i]\big) \)
- 时间戳 x ∈ {`d`, `f`}（单位为 tick）：\( L_x = \frac{1}{n}\sum_i \big(\hat x_{t+1}[i] - x_{t+1}[i]\big)^2 \)
- mask_one m ∈ {`s`, `u`, `v`, `s_last`}：\( L_m = \mathrm{CE}\big(\mathrm{softmax}_i\,\ell^{m}_{t+1}[i],\ h^{m}_{t+1}\big) \)
- 全局时钟：\( L_{time} = (\hat{\tau}_{t+1} - \tau_{t+1})^2 \)

单步损失 \( L_t = \sum_{k} w_k L_k \)，10 个字段的权重 \( w_k = 1 \)。batch 损失：

\[ \mathcal{L} = \frac{1}{T-1}\sum_{t=0}^{T-2}\ \frac{1}{B}\sum_{b=1}^{B} L_t^{(b)} \]

与 BFS 的 reduction（先对节点和图取平均，再对步取平均）相同。

- **每一步都监督，所有字段都参与**；四组的目标、mask、权重完全相同。
- **有效位置 mask**：同一 n 下全部图都有 3n 个 hint，mask 全为 1。代码会断言 batch 内长度一致；如果不一致则报错，不做隐式 padding。
- **终态**：最后一步的目标就是终态 h_{T−1}，不加额外的吸收步。
- **B/D**：使用同一个损失；被污染单元上的损失只作为子集单独记录（恢复损失），不额外加项。
- **不伪造标签**：没有阶段、终止或回溯标签的监督，因为 CLRS 不提供这些标签。
- tick 单位的 MSE 在训练初期数值很大（目标最大为 2n）。AdamW 对损失整体缩放不敏感，但它会影响字段之间的相对梯度。我保留这个定义（精确解码要求误差小于 0.5 tick），把它列为待预检观察的风险。

---

## 8. 污染与恢复设计

### 8.1 训练污染（只用于 B、D）

对齐 BFS 2×2 的机制：每个 batch 抽取一次计划，污染作用在**进入第 t 步的模型自身状态**上，之后继续 free-running，不会被教师状态覆盖。

- **计划**：batch 硬币 c ~ Bernoulli(0.05)。对每个 t、每张图、每个单元，抽取 token 随机数 u ~ U(0,1) 和目标值。**四组都抽取同一套计划张量**，所以随机数流与组别无关，B 与 D 在同一 seed 下得到逐元素相同的计划。计划生成器独立于 dropout 和 shuffle 的随机数（seed + 1000003，与 BFS 相同）。
- **候选（论文的 `last` 策略）**：在教师 hint t 中刚被写入的单元，即 \( C_t = \{\text{cell}: h_t \neq h_{t-1}\} \)，t ≥ 1。
- **选中**：\( M_t = c \wedge C_t \wedge (u < 0.5) \)。
- **字段与错误族**：

  | 错误族 | 字段 | 粒度 | 目标值（均匀抽取，允许等于原值，与论文 / BFS 一致） |
  |---|---|---|---|
  | parent | `pi_h` | 节点 | 0…n−1 |
  | stack | `s_prev`（节点）、`s_last`（图） | | 0…n−1 |
  | visit | `color` | 节点 | 0…2 |
  | timestamp | `d`、`f`（节点）、`time`（图） | | d/f：0…time_t；time：0…2n |
  | control | `u`、`s`（图） | | 0…n−1 |

  多字段联合污染自然出现：同一步写入多个单元时（例如 PUSH 同时写入 `pi[w]`、`color[w]`、`s_prev[w]`、`s_last`），每个单元独立以 0.5 的概率被选中。`v` 不参与污染（CLRS 从不读取它）。
- **算子**（与 BFS 相同的"形状保持"思路）：
  - 类别型（指针行、color 行、mask_one 分布）：把当前 argmax 位置和目标位置的概率**互换**。离散组的 one-hot 因此精确变成 one-hot(目标)；连续组的概率多重集合不变，模型无法通过"锐度"识别哪里被污染。
  - 标量（d、f、time）：\( x \leftarrow x + (\text{target} - \mathrm{round}(x)) \)。离散组精确等于目标值；连续组保留小数残差。
  - 被污染的值 `detach`。hidden Z 不变（与 BFS 一致）。
- **训练目标不变**：仍然是教师 h_{t+1}。污染在 D 中通过 soft 字段进入后续步，在 B 中通过 one-hot 字段进入后续步，两组都不会被教师状态覆盖。
- **记录**：选中单元数、相对教师实际出错的单元数（目标等于教师值时不算错）、相对模型状态实际改变的单元数、未选中单元是否被误改（应为 0）、被污染单元上的下一步损失、一步恢复率（下一步输出等于 h_{t+1}）。

### 8.2 状态约束分析（对你列出的问题逐条回答）

| 污染 | 语义后果 | 能否从其余字段恢复 |
|---|---|---|
| 灰 → 白 | 节点会被当作未访问，可能被再次入栈，产生重复 tick 和 pi 环；违反"白色节点未被触碰""栈与灰色节点一致" | 能：d>0，或者节点在 s_prev 链上 |
| 刚变灰的子节点 → 白 / 黑 | 违反栈与颜色一致性；黑色但 f=0 不可能 | 能：它就是 s_last |
| 栈顶 `s_last` 错 | 下一步会从错误节点扫描、错误出栈，后续回溯顺序被打乱 | 能：栈顶是灰色链中没有被任何灰色节点的 s_prev 指向的那个节点 |
| `s_prev` 错 | 栈链断裂或成环，之后出栈到错误的父节点 | 能：栈上节点 s_prev = pi |
| `pi_h` 错 | 破坏 DFS 树（可能成环或指向非边） | 能：在栈上时 = s_prev；PUSH 时 = u；完成后由区间嵌套确定 |
| `f` 错 | 产生重复 tick 或 f < d 等不可能的时间顺序 | 能：FINISH 时 f[u] = time |
| `d` 错 | 同上 | 能：DISCOVER 时 d[u] = time |
| `time` 错 | 时钟与已发的 tick 不一致 | 能：time = max(d, f) |
| `u`、`s` 错 | 控制位置错误 | 能：u = s_last 或 pi[s_last]；s = 栈底 |

同一节点的冗余字段同时被污染时（例如 PUSH 时 `pi[w]` 与 `s_prev[w]` 同时出错，概率 0.25），仍然可以通过 `u`（PUSH 后 u = 父节点）恢复。

### 8.3 测试阶段的反事实干预（与训练污染严格区分）

- **共享计划**：每个测试规模一份（`data/recovery_plan_n{32,64,128}.pt`）。每张图、每种条件抽取一个 (注入步 t, 目标节点, 错误值)，只依赖输入和标签，四组读取同一份计划，并记录 SHA256。
- **条件**：`color`、`parent`、`stack_prev`、`stack_top`、`discovery`、`finish`、`control`、`joint`（同一节点的 color + parent + d 同时出错）。错误值保证与教师值不同。目标节点从"在 hint t 中有意义"的节点里抽取（例如 parent 条件只从已发现的非根节点中抽）。
- **起点**：
  - `teacher`：在第 t 步把状态替换为教师 hint t（离散为 one-hot；连续为 one-hot 字段 + 自然 rollout 的 hidden，与 BFS 相同）；
  - `natural`：直接在模型自己的第 t 步状态上注入。只有目标单元在注入前正确的图才计入（eligible）。
- **对照**：每个起点同时跑一条不注入的 clean 轨迹，dirty 和 clean 都运行到第 3n−1 步（终态）。
- 算子与训练相同：离散组写入 one-hot，连续组使用形状保持的互换。

---

## 9. 评测指标及数学定义

记 \(\hat h_t\) 为模型第 t 步的解码状态，\(c_t(x) = [\hat h_t(x) = h_t(x)]\) 为单元 x 的正确性。core 字段 = 除 `v` 以外的 9 个字段。所有评测都从 hint 0 开始 free-running，主预算为 3n−1 步。

### 9.1 Exact

- 字段准确率：\( \mathrm{Acc}_k(t) = \mathbb{E}_{b,x\in k}\, c_t(x) \)，对 color、parent（pi_h）、d、f 以及其余字段分别统计，并给出逐步曲线。
- Final State Exact：\( \mathbb{E}_b\,[\forall x\in \text{core}: c_{T-1}(x)] \)，对应 BFS 的 Exact FS。
- Trajectory Exact：\( \mathbb{E}_b\,[\forall t\in 1..T-1,\ \forall x\in\text{core}: c_t(x)] \)。
- 输出 pi Exact：\( \mathbb{E}_b\,[\hat{\pi}_{T-1} = \pi] \)。

### 9.2 Semantic（独立参考实现，与遍历顺序无关）

- **终态合法性**（`data/dfs_semantics.py`，已与穷举结果逐一比对）：
  - 时间戳 6 项：tick 构成排列、d<f、括号嵌套、父边存在于图中、父节点是紧邻外层区间、每条边 u→v 满足 d[v]<f[u]；
  - parent 3 项：是森林、树边存在于图中、兄弟顺序约束无环；
  - 完整性：全部节点为黑色。
- **Semantic FS** = 以上全部成立的图的比例。另外报告每一项检查的通过率。
- **中间状态合法性**（新写的向量化版本，逐步计算，与已有 numpy 版本做一致性测试）：8 项谓词（白色节点未被触碰、灰色未完成、黑色已完成、栈是一条链、栈与灰色节点集合一致、tick 不重复、time 等于最新 tick、u 在栈上），再加一项"非根节点的父边存在于图中"。报告逐步合法率和 Semantic Trajectory（全部步都合法）。
- Exact ⊂ Semantic。两者的差额即"合法但不同于 CLRS 顺序"的 DFS，单独报告，不计为错误。
- 逐步语义的局限：中间状态谓词是必要条件，不是充分条件。这一点会在报告中注明。

### 9.3 Self-Correction

对一次注入（目标单元 x*，注入步 t，之后第 k 步），dirty / clean 分别记为 \(c^{D}_{t+k}\)、\(c^{C}_{t+k}\)，参考值都是教师 h_{t+k}：

| 指标 | 定义 |
|---|---|
| Recovery Rate(k) | \( P[c^{D}_{t+k}(x^*) = 1 \mid \text{eligible}] \) |
| Recovery Steps | 首次 \(c^{D}_{t+k}(x^*) = 1\) 的 k；另报"稳定恢复"（从该 k 起直到终态都正确） |
| State Retention Rate(k) | \( P[c^{D}_{t+k}(x) = 1 \mid x \neq x^*,\ c_t(x) = 1] \)，clean 对照同理 |
| Error Propagation Rate(k) | \( P[c^{D}_{t+k}(x) = 0 \mid x \neq x^*,\ c^{C}_{t+k}(x) = 1] \)，即注入**造成的**新错误 |
| Over-correction Rate | 注入后第 1 步：教师不改写（\(h_{t+1}(x)=h_t(x)\)）、注入时正确、未被污染的单元被改错的比例；dirty 减去 clean |
| Downstream State Accuracy(k) | dirty / clean 轨迹在 t+k 步的 core 单元准确率 |
| 终态 | dirty / clean 的 Final State Exact 与 Semantic FS |
| Correct→Incorrect / Incorrect→Correct | 自然 rollout 中逐步的单元转移计数：\( \#\{c_{t-1}=1, c_t=0\} \)、\( \#\{c_{t-1}=0, c_t=1\} \)；比率分别以上一步正确 / 错误的单元数为分母 |

### 9.4 分层维度

| 维度 | 定义（全部来自教师轨迹） |
|---|---|
| 图规模 | n ∈ {32, 64, 128} |
| 轨迹长度 | 同一 n 下恒为 3n，因此改用注入后剩余步数 T−1−t 分桶 |
| 分支数量 | 教师 DFS 树中子节点数 ≥ 2 的节点个数 |
| 回溯深度 | 注入步之后连续 FINISH 事件的个数（待回溯长度） |
| 搜索深度 | 注入步的栈深 |
| 其他 | 注入时的阶段、目标节点的树深 |

统计口径：按图和 seed 汇总，不把节点当作独立样本。报告 A↔B、C↔D 的配对差以及交互项 (D−C)−(B−A)。

---

## 10. 与 BFS 2×2 的配置差异

**共享项原样继承**（运行时由脚本从 BFS YAML 读取，不手写）：seeds [42, 1234, 2025]；AdamW，lr 0.001，betas (0.9, 0.999)，eps 1e-8，weight_decay 0.01；无调度；**无梯度裁剪**；batch 32；100 epochs；每 epoch 1563 次更新；共 156,300 次更新；每 epoch 无放回 shuffle；FP32；matmul_precision medium；loss reduction；污染 batch_prob 0.05、token_prob 0.5、计划 seed 偏移 1000003；`corrupted_entries: detached`；evaluation batch_size 16；`selection: last_epoch`；两个 backbone 文件逐字节相同。

**DFS 必须不同的项**：

| 键 | BFS | DFS | 原因 |
|---|---|---|---|
| `data.*` | BFS 固定数据 | DFS 新数据：train n=32 50k（seed 720032），val n=128 1000（seed 820128），test n=32/64/128 各 1024（seed 920032/920064/920128） | 不同算法 |
| `rollout.initial_state` | parent=self, reach=source | CLRS hint 0，hidden 0 | 不同状态 |
| `rollout.steps` | max_valid_hints−1 | 3n−1（同一 n 下恒定） | DFS 长度固定 |
| `rollout.terminal` | absorbing_last_valid_hint | none_constant_length（断言长度一致） | 无 padding |
| `rollout.*_feedback` 描述 | parent/reach | 10 个 DFS 字段 | 字段不同 |
| `loss.*` | pointer CE + reach BCE | 10 个字段（第 7 节） | 不能复制 Parent/Reach 损失 |
| `corruption.candidates/targets/operations` | 新到达节点；pointer/reach | 刚写入的单元；第 8.1 节的字段、目标和算子 | 字段不同 |
| `validation.loops` | max_valid_transitions+1 | 3n−1 | 预算来自 n |
| `validation.metrics` | loss、CE、BCE、exact_fs、semantic_fs | loss、逐字段损失、final_state_exact、semantic_fs、pi_exact | 字段不同 |
| `evaluation.loops` | 12 | 3n−1，额外诊断 +1、+8、+n | DFS 轨迹长度 |
| 额外 checkpoint | 只有 last | last（**主选择规则不变**），另存 best.pt（按 val Semantic FS，平局用 val loss），只作为参考 | 第一轮任务要求保存 best 与 last；不使用测试集 |
| 审批环境变量 | `BFS2X2_GPU_APPROVAL` | `DFS2X2_GPU_APPROVAL` | 避免与 BFS 队列混淆 |

**与论文配置的冲突**（只报告，不修改）：`causal_attn` 改为 false（与 BFS 相同）；论文是教师强制单步训练，本实验按你的要求统一使用 free-running；`relpos_win_size=64` 小于 n=128。

---

## 11. 预计训练成本

**实测**（CPU，batch 32，n=32，统计 autograd 保存的张量）：

| backbone | 每步激活 | 95 步合计 |
|---|---|---|
| 2L/256 | ≈119 MB | ≈11.3 GB |
| 4L/384 | ≈285 MB | ≈27 GB |

再加上参数、优化器状态和临时缓冲，预计显存峰值约为 2L/256 14 GB、4L/384 32 GB。BFS 队列使用的 `memory_fraction=0.22`（80 GB 卡约 17.6 GB）不够 4L/384 使用，DFS 预检需要单独设定（例如 0.45）。

**速度外推**：BFS 实测 2L/256 为 9,024 s / 156,300 次更新，4L/384 为 14,484 s，每次更新约 3 步，即每步约 0.019 s 和 0.031 s。DFS 每次更新 95 步，并且输出头更多：

| | 每次更新 | 100 epochs 训练 | 每 epoch 验证（n=128，1000 张，383 步） | 每个 run 合计 |
|---|---|---|---|---|
| 2L/256 | ≈1.8 s | ≈78 h | ≈2–3 min，100 次共约 4 h | ≈80 h |
| 4L/384 | ≈2.9 s | ≈128 h | ≈3–4 min，共约 6 h | ≈135 h |

- 24 个 run 合计约 12×80 + 12×135 ≈ **2,600 GPU 小时**；8 张卡全部空闲时约 13–14 天。
- 这是 BFS 2×2 的约 30 倍。GPU 预检（每组 1 个 seed 跑 1 个 epoch）会给出实测值，单个 epoch 本身约需 0.8–1.3 小时。
- 测试评测（含反事实干预）每个模型每个规模约 10–20 分钟。
- 磁盘：数据约 70 MB；checkpoint（last 含优化器）2L 约 30 MB，4L 约 115 MB；24 个 run 的 best+last 共约 2.3 GB。`/nfs-data/sdd` 只剩 12 GB，够用但余量不大。

---

## 12. 尚未解决的问题

1. **算力**：约 2,600 GPU 小时。是否需要缩减（例如先只做一种容量，或减少 epoch），需要你决定；我不会擅自改动 BFS 对齐的训练预算。
2. **不裁剪时的稳定性**：上一轮小规模检查中，不裁剪的配置会发散。free-running 的 95 步 BPTT 预计更不稳定。GPU 预检的第一个 epoch 会记录梯度范数和非有限值（出现即停）。是否加裁剪需要你批准。
3. **free-running 的监督错位**：训练早期模型一旦偏离轨迹，后续输入都已偏离，目标却仍是教师 h_{t+1}。BFS 也是如此，但它只有约 3 步；DFS 有 95 步，影响会大得多。
4. **tick MSE 的尺度**（第 7 节）。
5. **D 的 hidden 通道不被污染**（与 BFS 一致），模型可能绕开被污染的字段，直接从 Z 读取正确信息。这会在恢复评测中通过 teacher 起点与 natural 起点的对比体现出来。
6. **n=128 的 Exact 很可能接近 0**：需要连续 383 步不出错。逐步曲线和 Semantic 指标才是规模泛化的主要观测量。
7. `relpos_win_size=64` 小于 n=128。
8. **分支分层样本不均**：p=0.5 时 DFS 几乎是一条路径。
9. **目录**：`new/` 已并入 git 仓库，`dfs_2x2_v1/` 目前未被 git 跟踪。上一轮的草案配置被新配置取代，但没有删除。
10. **BFS 预检队列正在等待资源**：DFS 的任何 GPU 任务都不会与它竞争，也不会修改它的配置。
