# BFS 与 Recursive Latent Space Reasoning：第一阶段对齐审计

审计日期：2026-11-22，北京时间约 14:38。范围为当前 `bfs_paper_aligned_v1` 的实际依赖链、原作者对应实现、论文 v1，以及固定数据和 A 组三个最终 checkpoint。不是对仓库所有无关模型的穷尽审计。

**结论：当前实现有逐步状态监督及离散反馈，不能继续沿用“只有最终输出监督、没有 latent supervision”的旧判断；但它是 BFS 任务迁移，并非论文 DAG 实验的严格复现。n=128 失败已定位到第一轮扩展的规模泛化，不能仅用循环不足、parent 多解或终态不稳定解释。具体架构因果还需要控制变量实验。**

本阶段只新增审计证据、独立诊断及数学参考实现，没有修改生产训练/评测代码、删除结果或启动新训练；原有训练队列未停止。第二阶段须由用户确认后实施。

## 1. 当前结果与证据范围

正式结果来自 `current_summary.json`：每个 seed、每个规模 1,024 张固定测试图；均值及样本标准差跨 seed 42、1234、2025 计算。以下 Pointer 是旧脚本的**全节点精确 parent 准确率**，包括 self 哨兵，不等于只在可达非源节点上的 pointer accuracy。

| A 组测试规模 | 数据集统一循环数 | 全节点 Pointer % | Reach % | Fully Solved %（reach 与 parent 全部正确） |
|---|---:|---:|---:|---:|
| 32 | 5 | 100 ± 0 | 100 ± 0 | 100 ± 0 |
| 64 | 4 | 99.449 ± 0.534 | 100 ± 0 | 79.948 ± 14.490 |
| 128 | 4 | 14.835 ± 14.196 | 23.051 ± 24.294 | 0 ± 0 |
| 128 | 64、128 或 256 | 16.914 ± 15.633 | 27.782 ± 28.109 | 0 ± 0 |

状态快照 `status_snapshot.jsonl`：A 三个 seed 已完成 100 epoch / 156,300 更新；B seed42 已完成 epoch37 / step57,831，最近 n128 验证 Fully Solved=0、Reach=66.252%、全节点 Pointer=30.773%。这只是训练中验证，不能与 A 最终测试或论文最终曲线直接比较。B 其他 seed 与 C 仍 pending，不能给出完整 ABC 优劣结论。

新增只读诊断使用各固定测试集**前 64 张**，CPU 推理，不替代正式测试。所有 A checkpoint 均验证 epoch=100。

| seed | n128 第一轮新访问节点召回 | 正确教师输入下第二轮新访问召回 | n64 的 d+1 精确/合法 Fully Solved | n128 的 d+1 精确/合法 Fully Solved |
|---|---:|---:|---:|---:|
| 42 | 0 / 2,039 | 6,047 / 6,083 | 50/64；52/64 | 0/64；0/64 |
| 1234 | 0 / 2,039 | 6,061 / 6,083 | 48/64；56/64 | 0/64；0/64 |
| 2025 | 1 / 2,039 | 6,061 / 6,083 | 58/64；64/64 | 0/64；0/64 |

这里的第二轮是重新喂正确第一层教师状态，不是模型自己恢复。全节点 teacher-forced 平均 Reach 约 88%，会被未变化节点及后续容易转移稀释；第一层新访问召回才暴露失败位置。seed42 自由运行在这 64 张 n128 图上仅保留源节点可达，从 d 到 d+8 都不恢复。其它 seed 增加循环能改善节点指标，但整图仍为 0。必须保留这些不同口径。

## 2. 证据和调用链

远程根目录 `N=/nfs-data/sdd/cuiyuehan/loop_self_correction/new`；原仓库 `O=/data/cuiyuehan/project/loop_self_correction/algorithmic-generalization-transformer-architectures`。下文行号对应本目录 `sources/` 快照；生产 BFS 文件原路径为 `N/experiments/同名文件`。原作者文件 `original_model.py`、`original_eval.py` 分别来自 `O/experiments/model.py`、`O/experiments/evaluation/eval_model.py`。论文来源为 https://arxiv.org/abs/2510.14095 ，本地 PDF 为 `../../references/2510.14095v1.pdf`。

```mermaid
flowchart TD
  Q["run_bfs_aligned.py 队列"] --> A["clrs_bfs_aligned.main"]
  A --> D["fixed_data / batch：固定缓存与 epoch shuffle"]
  D --> S["CLRS BfsSampler → graphs.bfs → probing"]
  A --> M["aligned.Model → v2.Model → scale.Model"]
  M --> T["new/Simtransformer TransformerEncoder"]
  A --> L["v2.train_loss → teacher / noise → scale.loss_fn"]
  A --> E["aligned.validate；v2.evaluate / recovery / counts"]
  E --> R["evaluation.json → 汇总"]
```

`scale` 还通过旧 `clrs_bfs_recursive_train` 导入配置辅助函数；这不代表训练执行旧脚本的 main。当前训练入口是 aligned，而不是 v2 文件末尾那套 1,000 steps、hidden128、lr3e-4 的默认 CLI。

远端确认的 SHA256：

| 文件 | SHA256 |
|---|---|
| clrs_bfs_aligned.py | 2199685d382df5efe67a43506d5a9d2cc4e98a21e393e65364eff8cef97fa9a0 |
| clrs_bfs_v2.py | b7a2fe83f08477e77adfd086bbc2078829ce33385532ad09c64c71e48b7a5525 |
| clrs_bfs_scale.py | 2dcedb514bb088d02a002d4e348979711e90cc99136b5e48406eaef22486c28e |
| strict_unlocking_A/model_config.yaml | 17ccfcb4723769adb59edb98f6225f20b47d815b87d213779f17b90fc34f2536 |
| strict_unlocking_B/model_config.yaml | 1787c0435b1f2ba73aad0bc2989ebea01e7e834b13b88e9cfd51a5e2c729c6b1 |

这些证明审计时版本，不自动证明历史 checkpoint 的全部依赖未变。checkpoint 只保存训练入口与训练数据 hash，未完整保存所有导入模块，属于可追溯性缺口。

## 3. 论文、作者代码、BFS 的逐项对照

| 机制 | 论文与作者实现证据 | 当前 BFS | 判定 |
|---|---|---|---|
| 数据生成 | §3.1，PDF pp6–8：模23 DAG，叶节点赋值，非叶节点加减乘，随机变量名；代码 dag_generator:254 从较早节点采样父节点 | 无向含环随机图，随机源节点，输出 reach/parent | 任务迁移，不能认为只换 head |
| 规模 | 论文训练 N≤32，测到128；随附 ADD 配置32节点、6叶、入度1–3、最大深度6；验证128、最大深度36 | 固定32节点训练，64/128测试；实际 BFS 深度反而下降 | 节点规模对应，计算深度不对应 |
| 迭代语义 | §4.1：每轮计算更深一层；叶子方程深度1，代码节点深度0 | t=0 已初始化源节点；每轮扩展一跳 | 可迁移，需明确编号差异 |
| latent supervision | B.2，式5：监督 Depth≤t 的 VALUE；式6按因素和时间求和 | 每轮从 Transformer 隐状态读出 pi/reach 并监督；A/B 反馈其离散状态 | 有语义状态监督；不是直接 L2 回归 hidden，也不需要如此定义 |
| 实际 loss mask | original_model:456,535–551：教师未来值是 EMPTY；默认 fast loss 对所有 factor 位置取 CE 均值，use_pos_focus=False | scale:105 对所有节点 pi CE + reach BCE；未发现位置 pi=self | **论文公式与默认代码有差别**；BFS 未泄露未来 parent，但也不等于式5 mask |
| teacher forcing | B.3允许离散教师输入；original_model:469 fast 将时间维展平、教师转移并行 | A/B 每轮教师状态，C 连续自由运行 BPTT | A/B 大体对应；C 是新增实现 |
| 离散化 | B.1/B.3，式7：四因素 argmax → 各因素 embedding 求和 | A/B pi argmax/one-hot、reach阈值，清零 hidden，再图特征编码 | 有离散瓶颈；re-embedding 不是原因素词表实现 |
| self-correction | B.4：随机污染 VALUE；original_model:420,510：batch门控、token替换，包含抽回原值可能 | B 同时替换 pi 与 reach；C 对 hidden 加 Gaussian | B 为 BFS 迁移；C 为论文没有报告的新组合 |
| Fully Solved | §3.1所有节点值正确；original_metrics 对非padding的因素进行全序列比较 | counts:100 的 joint_graph_acc 同时要求全部 parent/reach 正确 | 主指标可对应；graph_acc 单独只是 parent |
| OOD/额外循环 | original_eval:36,205：数据集 max_depth+2；基础计算是代码深度+1 | evaluate:113：数据集 max(H−1) 至少1，再+1；另测 n/2,n,2n | 相同“基础+1”预算思想；不是逐样本自适应停止 |

**不能宣称作者默认代码只对已知 VALUE 算 loss。** `value_avail_pos` 首先构造教师目标与污染候选；默认 fast loss 没有用它屏蔽所有未来位置。原代码 `reduce_batch` 仅移除整列都 padding 的位置，不能据此断言每个样本 padding 都完全排除于训练损失。论文式6的书写也有因素索引表达不严谨处；比较应以明确公式/实现分开列出。

原作者污染还有值得单独记录的时序差异：`batch_depthwise_inputs=batch_ext[:-1]`，而传给污染函数的 `value_avail_pos` 对应 `batch_ext[1:]`。因此 `last` 的候选来自本轮目标中新出现的值，未必是注释所说的“输入里上一轮已经算出的值”。BFS `candidates(t)` 按当前输入新增访问节点选取，并不逐索引复刻这一细节。第二阶段应分别命名 `author_indexed` 与 `previously_available`，用夹具核实，不静默“修正作者代码”。

原 `max_train_loop=8`、`max_val_loop=36` 是配置，不是所有样本实际循环次数；默认 fast 路径按 batch 深度构造转移，没有以8截断。作者评测使用数据集深度上界，不是模型学习 halting，也不是每个样本动态检测收敛。BFS 逐样本真实 d 的预算应标注 **oracle depth**，它需要答案相关计算，不是可直接部署的免费停止器。

## 4. 训练配置到底对齐了什么

| 项目 | 当前 aligned 实际值 |
|---|---|
| 数据 | 50,000固定 n32，训练数据 seed710003；验证1,000张 n128 seed810003；测试每规模1,024张 seed910003 |
| 模型 seeds | 42、1234、2025；三组共用固定数据 |
| batch / epoch | 32 / 100；每 epoch 1,563更新（最后一个batch16），共156,300 |
| 优化 | AdamW，lr=.001，betas=(.9,.999)，eps=1e-8，wd=.01；无scheduler、无gradient clipping |
| 数值/执行 | float32、matmul_precision=medium；eager，未用作者 compile=true |
| A | DeBERTa，2层、hidden256、16头、attention/residual dropout .1 |
| B | DeBERTa，4层、hidden384、16头；与论文B.5最佳纠错模型规模对应 |
| C | A 的规模，连续反馈及 hidden noise；没有对应的论文最佳配置 |
| 结构例外 | 所有组 causal_attn=False；BFS 图编码、pairwise pointer 和 reach head；relative window64、shift0 |
| 纠错 | batch概率.05、候选节点概率.5；C sigma=.1；没有另加随机终态延长训练 |
| 选择 | 保存last epoch，非测试集择优；验证不是训练early stopping |

复用 batch、epoch、optimizer 等是对齐可迁移超参数，不代表计算量、序列长度或训练目标相同。DAG 一节点对应多个 token，BFS 一节点一行；DAG固定有限值域23，BFS parent 候选数量随 n 增长。A/B 不同容量适合复现作者各自最佳配置，但不能由二者差值单独推断纠错效果。

## 5. Ground Truth 与分布复核

`clrs_samplers.py:483` 的 BfsSampler：源节点均匀抽取；`directed=False, acyclic=False`，允许环。`_random_er_graph:227` 在 undirected 分支执行 `mat *= mat.T`，原始 p=.5 导致非对角有效边概率 **.25**，不能把平均度解释为 .5(n−1)。`clrs_probing.py:232` 的图探针加单位阵，因此模型看到全部自环；下表边数/度均排除自环。

`clrs_graphs.py:177` 每轮先记录 hint，再用上一轮累计 reach 扩展。循环 i、j 按升序扫描，仅当 pi[j]==j 且 j非源时第一次赋 parent。故合法 parent 可多解，但**CLRS 的精确标签规则明确：最短路径前一层的最小编号父节点**。不会因后续重复访问覆盖 parent。输出应同时报告 canonical 与 shortest-legal 指标，不能用后者替换原主指标。

| 数据 | 张数 | 平均最大距离 | 平均度 | 密度 | 最大距离直方图 |
|---|---:|---:|---:|---:|---|
| train32 | 50,000 | 2.87294 | 7.74971 | .24999 | 0:8；2:7,126；3:42,070；4:795；5:1 |
| test32 | 1,024 | 2.85938 | 7.73761 | .24960 | 2:158；3:852；4:14 |
| test64 | 1,024 | 2.48438 | 15.72159 | 约.25 | 2:528；3:496 |
| val128 | 1,000 | 2.03000 | 31.73089 | 约.25 | 2:970；3:30 |
| test128 | 1,024 | 2.02734 | 31.76068 | .25008 | 2:996；3:28 |

完整边数、平均可达距离、连通性、parent选择数量、缓存hash在 `distribution.json`。训练213张图含不可达节点，test32有3张；n64/128本次数据全可达。训练可达比例99.9717%，test32为99.9908%。在可达非源节点中，多合法parent占比从训练52.92%上升至test128的74.75%，平均合法选项约2.16→6.18。

独立 BFS 检查全部 **54,072张**缓存图：`H_valid−1=d_max`、parent合法性、最终hint pi与output一致性、无向对称性均无异常。这里的全量检查不等于每个中间hint每个字段都已独立逐元素比较；中间转移语义由源代码及8种参考夹具交叉检查。生产逐hint全量对照列入第二阶段。

当前 OOD 混合了：节点数/序列长、平均度、候选parent数量、pos=i/n的网格精度、相对位置跨度。**不是 BFS 深度 OOD**。pos并非固定n=32分类器词表，所以不是“n128遇到未训练节点ID embedding表项”；相对位置embedding却确有未被训练长度覆盖的索引。

## 6. 代码问题清单（严重程度为研究结论风险）

| 程度 | 位置 / 函数 | 事实与影响 | 最小处理 |
|---|---|---|---|
| 高 | transformer:7,256,306；aligned:20 | DeBERTa window64 shift0夹到[-63,0]；n32训练只出现[-31,0]。n64开始用未覆盖负偏移，n128还截断；双向attention正偏移全并到0 | 独立位置编码消融，不能直接宣称主因已证实 |
| 高 | v2:26 Model.step | adj@base/degree是邻居均值；稠密图下单个source信号随degree变小，attention也随长度改变竞争 | 记录第一轮logit/degree/位置分桶；matched-degree对照；聚合方式独立消融 |
| 高 | scale:105 loss_fn；v2:79 | 全节点self CE与已发现parent CE混合；与论文式5不同，但和原代码EMPTY监督有相似性 | 保留author-code-like基线，另加paper-mask组 |
| 高 | aligned:20 / v2:79 | A/B容量不同；C同时变连续反馈、rollout及噪声 | 同容量、同训练策略的成对纠错对照；不可拿ABC差异作单因果 |
| 中 | v2:49 teacher | 按min(t,H−1)取标签；较短轨迹在batch内重复终态 | 独立记录/掩码时间padding；不得与节点depth mask混淆 |
| 中 | v2:62 discrete_noise | 同一mask同时改pi/reach，可抽回原值，可改source或给非边parent | 分字段、报告实际变化数；输入污染可故意语义错误，标签必须保持clean |
| 高 | v2:135 recovery | 所有组测离散字段污染；C训练扰动hidden，却只重置语义字段做离散污染测试 | 区分teacher-terminal语义恢复、自然rollout恢复、C hidden恢复 |
| 中 | v2:100 counts | node_acc与graph_acc只指parent；虽已保存joint_graph_acc，容易被错读 | 主表改明确列名，保持旧列不变；主指标使用joint |
| 中 | v2:113 / aligned:62 | 统一数据集oracle预算，非逐样本停止；额外n/2,n,2n与深度无关 | 保存原预算，另报告每样本d+K及固定预算 |
| 中 | aligned:89 config | 仅记录入口/数据hash，没有依赖树/CLRS版本与完整运行来源 | 保存全依赖manifest、环境、checkpoint/config hash |
| 运行阻塞风险 | 服务器df与本次Torch导入 | 系统盘/默认tmp 100%，实际发生tempfile无可用临时目录错误 | 后续作业显式使用有空间TMPDIR；另行确认清理范围，本阶段不删除 |

C 的 `inp += hidden_input(h)` 同时仍重建 pi/reach图特征，连续state包含 soft pi、soft reach和z，并非原文仅隐藏向量的同构替换。初始h=0时，sigma使用RMS下限.1，因此首轮也会在原本零hidden上注入噪声。必须作为研究扩展记录。

## 7. 数学契约与可执行参考

以下是**建议的paper-mask BFS实验契约**，不声称等同作者默认fast loss。参考代码 `reference_contract.py` 实现独立BFS、mask、masked pointer NLL与两种Fully Solved，未接入生产。

### 7.1 状态与时间

图g的有效节点指示V_gv∈{0,1}，源s_g，d_gv=dist(s_g,v)，不可达为∞。t=0表示源已访问；执行一次转移后t=1。D_BFS(v)=d_gv+1只是与论文叶子深度1对齐的编号，不凭此额外执行一轮。

\[
r^*_{gv}(t)=\mathbf1[d_{gv}\le t],\quad f^*_{gv}(t)=\mathbf1[d_{gv}=t],\quad M^p_{gv}(t)=V_{gv}\mathbf1[0<d_{gv}\le t].
\]

无节点padding时V全1。本文的∞在参考实现中用−1存储，计算mask时显式检查d≥0。

\[
\pi^*_v=\min\{u:(u,v)\in E,\ d_u=d_v-1\}\quad(0<d_v<\infty).
\]

源与未发现/不可达节点采用pi=v，分别结合reach区分ROOT与NONE。这保留CLRS编码。显式新增ROOT/NONE类别是另一项输出字母表消融，不能与mask修改捆绑。

正确的累计reach+pi及固定图/source足以实现这里的同步BFS：扩展累计reach的邻接闭包，只对首次发现节点赋parent。不需要队列head或frontier head才能定义正确转移。frontier可由相邻两轮reach差分获得，但模型是否受益应另做实验。

### 7.2 损失、padding与归一化

令P^t_gv(u)为pointer softmax，a^t_gv为reach logit；padding候选u先在softmax中屏蔽。对目标时刻t≥1：

\[
L_p^{(t)}=\frac{\sum_{g,v}M^p_{gv}(t)[-\log P^t_{gv}(\pi^*_{gv})]}{\max(1,\sum_{g,v}M^p_{gv}(t))},
\quad
L_r^{(t)}=\frac{\sum_{g,v}V_{gv}\,\mathrm{BCEWithLogits}(a^t_{gv},r^*_{gv}(t))}{\max(1,\sum_{g,v}V_{gv})}.
\]

Pointer没有有效节点时贡献为0，不产生NaN。Reach监督全部有效节点，未发现节点在当前时刻为0，不意味着它最终不可达。源/不可达parent不进上面的pointer项，但终态指标仍严格检查其约定。

这一点带来必须处理的闭环问题：若去掉未发现self监督却把任意预测pi直接反馈，`p@base`仍会读取这些任意值。因此先做仅mask的诊断组；再独立做“由**预测**reach将未发现pi规范化为self”的组，或者保留独立NULL/self损失。不能悄悄使用真实reach规范化推理，也不能把mask+规范化称为单变量。

若加入frontier head，独立定义
\(L_f^{(t)}=\sum V\mathrm{BCE}(b^t,f^*(t))/\max(1,\sum V)\)。默认λf=0。

\[
L=\sum_{t=1}^{T}w_t[\lambda_pL_p^{(t)}+\lambda_rL_r^{(t)}+\lambda_fL_f^{(t)}],\quad w_t=1/T,\ \lambda_p=\lambda_r=1.
\]

这是明确的每步均值，再时间等权平均；不是论文未归一化求和的数值等价。基线也按时间平均，便于只改mask。需同时记录各项分母，避免样本/时间加权无意变化。逐图平均会改变大/小图权重，也应另列配置。

时间上，复刻当前clamp模式取各图目标min(t,H_g−1)，短轨迹被终态补齐；若排除补齐步骤，再乘有效转移W_gt=1[t≤max(1,H_g−1)]，且分母也纳入W。两者是不同实验。节点mask回答“本轮哪些节点有parent”，时间mask回答“这个图是否还有真实转移”，不能相互代替。

### 7.3 主指标与辅助指标

终态r*=1[d<∞]。定义q^exact_v=1[预测pi=canonical pi]，源/不可达要求self。定义q^legal_v在可达非源时要求边(预测pi,v)存在且d_parent=d_v−1，其它节点仍要求self。

\[
J^x_{gv}=\mathbf1[\hat r_{gv}=r^*_{gv}]q^x_{gv},\qquad
FS^x_g=\prod_{v:V_{gv}=1}J^x_{gv},\qquad
\%FS^x=100\,G^{-1}\sum_g FS^x_g.
\]

主指标为 **FS_exact**，FS_legal为另列的算法合法性诊断。Reach accuracy在所有有效节点统计；Pointer accuracy仅在0<d<∞统计，空分母报NA及count=0；Joint node accuracy在全部有效节点统计。源与不可达哨兵不能在Fully Solved里被漏掉。

分深度指标同时报告“节点距离d分桶”和“图最大距离dmax分桶”。不要用t代替d。误差传播至少记录：上一轮正确节点下一轮变错数/上一轮正确节点数（对相应时刻GT），以及FS_{t−1}=1到FS_t=0的图级比率；分母0时NA。新访问召回与误激活率分别报告，避免只预测不访问获得虚高准确率。

### 7.4 恢复与一致性

从同一状态构造clean/corrupted两条分支，共用图、注入位置与预算；标签始终clean。令I_g=1表示注入前该图在目标时刻语义正确，A_g=1表示污染确实改变相应状态（不是只抽到mask）。

\[
RR_k=\frac{\sum_g I_gA_g\,\mathbf1[\hat S^{corr}_{g,t+k}=S^*_{g,t+k}]}{\sum_g I_gA_g},\quad
CR_k=\frac{\sum_g I_gA_g\,\mathbf1[\hat S^{clean}_{g,t+k}=S^*_{g,t+k}]}{\sum_g I_gA_g}.
\]

主报告图级全状态恢复与相同eligible集合的clean保持率；终态注入用固定终态目标，中间注入用对应t+k目标。另报受损字段恢复率。C的hidden没有唯一正确向量标签，报告hidden实际扰动范数及后续语义恢复，不把hidden完全相等作为成功条件。

区分：教师终态重置恢复、自然rollout正确状态上的注入恢复、自然错误后的自发恢复。当前recovery只实现第一种，C甚至保留了与教师语义字段未必一致的model hidden。即使恢复率高，也不能证明存在“检测器”，更不能排除持续重算；检测机制须以后用中间表征干预与匹配重算对照研究。

状态一致性另报：reach是否退回0、非源已访问节点parent是否为边且指向较近层、source是否保持访问/self、尚未访问是否self、已确定parent是否无故改变。对于故意污染后的第一步，单调性违例可能是纠正误访问，不应机械判成修复失败；clean与corrupted分开统计。

污染输入可以故意违反真实BFS语义，否则无法研究纠错；必须保证字段在声明的表示域内、索引不越界、目标未被污染。是否排除source、是否限制parent为邻居、是否允许reach/parent不一致各自显式配置。随机VALUE替换迁移到parent并没有唯一标准。

## 8. 性能差距：按证据强度排序

1. **已证实：规模增大时第一步转移失败，而非只是长期rollout崩溃。** 正确教师输入的n128第一层新访问召回接近0；n32对应节点全部正确。先定位这个错误，再解释长循环。
2. **已证实：评测分布不是深度外推，而是多种规模分布一起变化。** 平均度约四倍，source在邻居均值中的相对贡献会变小；序列位置跨度与pointer竞争改变。平均度/聚合稀释是有代码支持的优先假说，尚未被单独干预证实。
3. **强架构风险：相对位置训练覆盖不足与双向窗口不匹配。** n32→64第一次引入未覆盖负偏移；n128再引入截断。未访问索引仍可能被权重衰减改变，因此准确表述是“没有任务相关前向梯度覆盖”，不是“权重从未变过”。需位置窗口/NoPE成对实验。
4. **已证实的任务差别：parent规范化选择更难、输出候选数随n增长。** 多合法parent在n64可解释部分exact失败，但n128换合法指标仍0，所以不是主要解释。
5. **待检验：全节点self/未知状态监督可能鼓励保持未发现状态。** 不能从第一步失败直接推断mask必然有效；作者代码也训练EMPTY，因此论文式5组与代码式组都应保留。
6. **已证实的结论混杂：A/B容量不同、C训练策略不同。** 尚无完整B/C结果，不能判断纠错是否弥补失败。Teacher-forcing可能放大分布偏移，但本次TF第一步也失败，不能只归咎exposure bias。
7. **当前证据不支持作为主要原因：循环不足、hint终态错位、仅合法parent被误罚。** 全量H−1核查无误，增加到256轮整图仍0，合法评测也未救回n128。终态稳定性可独立研究，不能预先作为失败主因或混入复现训练。

论文在DAG上接近满分，不意味着使用相同层数/optimizer就保证BFS接近满分。当前没有同预算、同选择过程的DAG重跑对照，无法给出“准确差距的唯一真正因果”或各因素贡献百分比。

## 9. 最小修改方案（未实施）

新增隔离目录 `N/experiments/bfs_audit_v2/` 与 `N/runs/bfs_audit_v2/`，不覆盖aligned/v2/scale或已有cache。baseline配置指向冻结来源快照；新实验保存完整依赖manifest。第一步只实现评测与契约，验证旧checkpoint在旧协议下逐条数值一致。

| 新文件 / 函数 | 内容 | 验证的假说 |
|---|---|---|
| state.py / oracle, canonical_parent, state_at_t | 独立距离、确定性parent、mask、padding与不可达约定 | GT与时间索引正确 |
| metrics.py / counts, fully_solved, recovery | 明确exact/valid、节点/整图、实际污染分母与clean对照 | 排除评测口径错误 |
| evaluate.py / evaluate_checkpoint | per-step TF/FR、per-sample d+K与旧统一预算并列 | 单步失败还是反馈失败 |
| loss.py / transition_loss | baseline_full与paper_discovered两种pointer mask；独立时间mask | 深度监督假说 |
| corruption.py / corrupt_fields, corrupt_hidden | reach-only、parent-only、joint与hidden；可复现注入记录 | 哪类状态可恢复 |
| model.py / build_model, encode_state | 优先包装冻结原模型；位置/聚合/规范化开关各自独立 | 架构与分布假说 |
| train.py / run | 相同数据、容量、seed与更新预算；拒绝覆写非空run | 控制变量与可追溯 |
| tests/test_contract.py 等 | 对8类图与生产损失/评测逐项对照；padding、off-by-one、标签泄漏 | 接入正确性 |

配置键建议：`pointer_mask`, `time_mask`, `null_policy`, `rollout`, `feedback`, `corruption_domain`, `corruption_fields`, `candidate_timing`, `exclude_source`, `corrupt_batch_prob`, `corrupt_node_prob`, `hidden_sigma`, `budget_policy`, `extra_steps`, `terminal_extension`, `data_family`, `target_mean_degree`, `pos_policy`, `aggregation`。默认均重现现有行为；任何新开关必须写进run名/manifest。

已运行 `reference_contract.py` 的单节点、链、星、菱形、环、孤立节点、不可达分量、多层图8种夹具，全部通过；覆盖独立同步更新、mask、masked NLL、exact/合法FS、fake padding、空mask与多父节点区分。**它不是生产模型单元测试已全部通过的证明**。第二阶段须加入PyTorch loss梯度、污染不改GT、t=0/H=1、混合长度padding以及teacher/free单步一致性测试。

## 10. 控制变量实验顺序

保留用户ABC定义：A=①②③，B=①②③④，C=①②+连续纠错；下面用R编号避免冲突。当前A已经离散化，因此“baseline+mask后再加discretization”不是一个新的独立变量，不能照搬这个命名。

| 编号 | 与对照仅改变什么 | 目的 |
|---|---|---|
| R0 | 冻结当前A，重评旧指标及新诊断 | 确认评测无回归，无训练 |
| R1 | R0的pointer loss仅改为discovered mask | 对照论文式5的迁移；其它语义不变 |
| R2 | R1仅加预测reach驱动的unvisited pi规范化 | 分离mask与反馈状态定义的影响 |
| R3 | 固定同一容量，clean vs discrete-corruption；先parent-only，再reach-only，再joint | 纠错成对对照，均保留exact FS |
| R4 | 2×2：full/discovered mask × hard/soft语义反馈，全部相同teacher输入策略 | 检查mask与推理反馈瓶颈；不等于hidden连续模型 |
| R5 | R4固定离散条件，TF训练与FR训练比较 | exposure bias；hard反馈的跨轮梯度中断明确记录 |
| R6 | 连续hidden反馈无噪声 vs 相同模型加hidden噪声 | 用户C的必要基线；不能只与A比较 |
| R7 | 同checkpoint的d+{0,1,2,4,8}、固定预算、原数据集预算 | 计算深度与终态稳定性，无训练改动 |
| R8 | 相同模型，仅位置策略变化（现状、对称窗口、NoPE分别成组） | 相对位置问题；对称窗口仍须检查训练覆盖 |
| R9 | 同checkpoint先测matched-degree数据；随后必要时新训练 | 平均度/长度分离 |
| R10 | 固定n，分层树/可控跨层边，单独改变dmax | 真正depth OOD；记录拓扑变化，避免称完全纯因果 |
| R11 | 同一协议，终态随机延长=0 vs 独立延长分布 | 终态稳定性研究，不混入复现组 |
| R12 | 在已通过检查的基线只加frontier head | 是否需要额外显式状态 |

R3至少在2L256和4L384各做一对，分离容量与污染。R4中teacher输入相同的hard/soft若无参数差异，训练本身可能完全一致；应报告为同checkpoint推理干预，不能算四个独立训练结果。真正离散/continuous-hidden训练比较需独立声明反馈路径、教师策略和梯度差异，不能声称完全只变argmax。

先R0与R7完成全1024图诊断；接着用seed42作有限预算代码/趋势检查，不能据此挑最终最优seed。进入正式比较时所有组均42/1234/2025、相同50k图、156300更新、optimizer、评测图、固定last选择。若改变数据或容量，分别登记新对照。小规模阶段主要过契约/数值检查，不设“准确率高就通过”的门槛。

matched-degree ER应使有效边概率q=k/(n−1)；当前CLRS采样器需传入p=sqrt(q)，而不是直接q。固定k会改变连通性、深度和多父节点数，必须分桶/匹配并报告，不能称完美单变量。向同图追加孤立节点能检查长度效应，但也改变节点比例、ID网格与全图指标，要配合仅原连通分量指标及全图指标，不能只报较好的一项。

要求的五张图：①FS_exact与FS_legal vs n分开；②FS vs循环，区分统一t和d+K；③reach新发现召回/误激活 vs节点d；④canonical/合法pointer vs d；⑤恢复率及clean保持率 vs实际污染率。所有图固定checkpoint选择，三seed均值±样本标准差，显示样本数与eligible数。当前全规模正式结果足够画①；新增64图诊断支持有限范围②；③④⑤的全量细分数据尚未齐全，不伪造曲线。

## 11. 可复制命令与输出格式

**现在可运行：只读状态检查**（PowerShell）：

```powershell
ssh -p 9901 cuiyuehan@211.81.55.158 '/data2/cuiyuehan/venvs/clrs-new/bin/python /nfs-data/sdd/cuiyuehan/loop_self_correction/new/experiments/status_bfs_aligned.py'
```

**本次已存在的诊断复跑**（先SSH登录，再在远端bash执行；CPU，读取全部缓存与A checkpoint，只覆写审计目录自己的JSON，不启动训练）：

```bash
cd /nfs-data/sdd/cuiyuehan/loop_self_correction/new
source /data2/cuiyuehan/venvs/activate-clrs-new.sh
export TMPDIR=/nfs-data/sdd/cuiyuehan/loop_self_correction/new/runs/bfs_alignment_audit_phase1/tmp
mkdir -p "$TMPDIR"
python -u runs/bfs_alignment_audit_phase1/audit_diagnostics.py > runs/bfs_alignment_audit_phase1/diagnostics.log 2>&1
```

**本地数学参考测试**（PowerShell）：

```powershell
& 'C:\Users\lenovo\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' 'C:\Users\lenovo\Documents\pku-self-correction\reports\bfs_alignment_audit\reference_contract.py'
```

第二阶段训练命令需要新增模块之后才能生成真实可执行版本。本阶段不提供看似可运行、实际文件不存在的train命令。确认后以 `bfs_audit_v2/train.py --config ... --seed 42 --out ...` 为拟定接口，先生成/审阅run清单，再通过契约测试，最后逐个启动；1234、2025使用同一配置。不会以旧入口直接开跑并冒称已应用新方案。

建议每行JSONL必备：`run_id, group_abc, contrast_id, seed, source_manifest_sha256, data_sha256, checkpoint_sha256, epoch, global_step, n, dmax_bin, t, budget_policy, teacher_forced, graphs, nodes, eligible_parent_nodes, loss_pointer_sum, loss_pointer_count, loss_reach_sum, loss_reach_count, fs_exact_count, fs_legal_count, reach_correct, new_reach_total, new_reach_correct, false_positive_count, corrupted_actual_count, recovery_eligible, recovered_graphs, clean_retained_graphs`。无适用项用null，不写0伪装结果。

建议汇总表列：`contrast_id, A/B/C, seed_count, n, depth_bin, protocol, checkpoint_selection, FS_exact_mean/std, FS_legal_mean/std, reach_mean/std, pointer_non_source_mean/std, joint_node_mean/std, recovery_mean/std, eligible`。先每seed计算指标，再对seed求样本标准差；不能把3072张图当作3072个独立训练seed。

审计证据：`distribution.json`、`checkpoint_diagnostics.json`、`current_summary.json`、`status_snapshot.jsonl`、`sources/`、论文PDF/文本、`audit_diagnostics.py`、`reference_contract.py`。本报告的统计结论可由这些文件重算。

## 12. 建议确认的第二阶段范围

建议先批准：隔离实现状态/指标契约、全量TF/FR逐步诊断与R0/R7，不动原ABC基线；完成回归后再单独提交R1/R2、位置编码和matched-degree的最小训练清单。随机终态延长、frontier和新ROOT/NONE均保留为独立后续消融。

暂停修改/新训练来自用户附件最后明确要求：“第一阶段只审计和提出方案……等我确认方案后，再进行第二阶段代码修改和实验运行。”不是额外审批流程。本阶段已完成这一审计交付，尚未执行第二阶段。
