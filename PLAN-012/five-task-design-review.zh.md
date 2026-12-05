# 五项迭代任务的自纠错实验设计与源码

**讨论问题**　同一个权重共享的 Loop Transformer，在训练时偶尔接到与正确计算不一致的中间状态，能否因此在**没有人工注错的 OOD 题上**做得更好？如果有收益，是哪些跨轮读取、使用或写入行为产生了差异，又付出了什么代价？

**材料范围**　PLAN-012 的五项任务现均支持 C（普通连续训练）与 D（连续自纠错训练）。两项图任务还支持离散通道，三个 Beyond 任务共用 MR 做 C/D，保留普通 DR 入口。附录内嵌本次实现及测试源码。下文的任务机制和 OOD 收益都是待检验的问题。

[先讨论的问题](#questions) · [两套模型的每轮计算](#models) · [五项任务逐项说明](#tasks) · [训练与评估提案](#study) · [源码与运行入口](#source)

<a id="questions"></a>

## 一、开跑前要回答哪些问题？

**RQ1 关注交接怎样改变。** 先刻画普通训练下，模型从哪里取回所需信息，怎样使用旧结果，本轮写下什么供之后续算。再比较自纠错训练是否改变了这些行为，以及变化是从训练的哪个阶段出现的。更少产生错误、较少向下游传播错误、出错后修回并保住别处的工作，都值得分别观察。

**RQ2 关注如何区分候选解释。** 模型可能学会抑制微小漂移、绕开可疑来源、利用上下文有条件地复用旧结果，或把额外依据写到其他槽；同一模型的不同位置也可能采用不同做法。特别值得区分的是，每轮都重算，还是先检验已有结果、只在冲突时重算。干净状态下对正确旧值的依赖，与冲突状态下对上游来源的依赖，需要在同一计算位置对照。进一步解释写入端，还需检验先前所留依据能否因果改变后续行为。

**RQ3 关注这些变化何时划算，以及如何引导。** 干净 OOD 是收益的主检验。配套观察 ID 拟合、误改已完成部分、恢复轮数和训练开销。若已完成的昂贵子结果会被多次复用，提前写下一份便宜可查的依据可能合算；若上游本来就能一轮重建，直接重算也可能经济。哪种情形实际发生，要由任务、计算预算和干预结果决定。

| 优先讨论的问题 | 它会改变哪项设计？ |
|---|---|
| **1. 每个任务的哪一种差异算错误？** | 最短路有逐轮距离真值。图着色有边约束、允许多解。三个序列任务有参考前缀状态，但模型只承诺给出终点。给隐藏向量命名为“第 k 步结果”需要单独验证。 |
| **2. 破坏什么，又给下一轮留下什么？** | BFS 的连续模型可改父指针和可达字段，保留本节点隐藏向量。现有图任务可覆盖整槽。MR 没有独立可写的语义字段。三种操作留下的修复依据、可训练的梯度路径不同。 |
| **3. 所谓恢复是否需要模型做任何事？** | 模运算和非双射函数会让不同中间值经后缀自然合流。图着色换成另一种合法颜色可能什么都没破坏。稀疏 KG 中，换了实体之后原后缀可能根本走不通。需要先定义事件的分母。 |
| **4. OOD 加大的是哪种困难，模型得到多少计算？** | 网格变大时同时改变跳数和距离类别。图着色减少提示也可能释放约束，让更多解合法。MR 的默认轮数随序列一起增长。应冻结主预算，并单独改变一个因素做诊断。 |
| **5. 收益由什么结果确认？** | 同题比较 C（普通连续训练）与 D（连续自纠错训练），分别报告干净 ID 和干净 OOD。注错后的恢复率回答鲁棒性问题。保住正确区域、减少传播、改善长链精度和节省实际算力各有不同判据。 |
| **6. 哪个观察能区分两个候选解释？** | “机械重算”和“校验后选择性重算”都可能把最终答案修好。至少要找出在**干净状态**和**冲突状态**下，对旧值、上下文或独立依据的因果依赖是否不同。优先选能让两种解释预测不同结果的任务和对照。 |

## 二、两套 Transformer 每轮实际做什么？ <a id="models"></a>

### 图模型　默认每一轮交换一跳消息

默认每轮一层邻域注意力，可通过 `--layers` 堆叠；每多一层，单轮感受野最多扩展一跳。默认每个节点有一个宽 64 的可变向量。输入还包括固定节点标记、节点优先数和邻边特征。最短路优先数恒为零，着色每题抽取随机优先数并跨轮固定。每轮开始时，自由节点取上一轮交接；源点或颜色提示取自己的初始符号嵌入。固定身份和优先数在每轮加回输入。图结构经邻居索引和边权读取，填充槽被遮住。

1. 节点 \(i\) 归一化自己的输入，用它产生 query。四个注意力头都能看自己和直接邻居。邻居 \(j\) 的表示先加上边 \(e_{ij}\) 的嵌入，再作为 key 和 value 的输入。边权因此既能影响“多看谁”，也能影响“从它读到什么”。
2. 注意力把邻居消息加权求和。节点做残差更新和前馈网络计算，经 LayerNorm 得到本轮写入 \(h_{t,i}\)，共享线性头把它映射成距离或颜色的 logits。各节点同步更新。直接依赖远处的源点信息需要多轮，模型依然可能利用局部统计猜对远处的值。
3. 连续模式把 \(h_{t,i}\) 交到下一轮。离散模式只交付 argmax 符号，再查嵌入表。当前图模型的离散 argmax 没有直通梯度；每轮自己的损失仍可训练共享参数。连续 `full` 让后续损失通过保留下来的状态训练先前写入；`detach` 保留相同前向数值并截断这条梯度。状态宽度说明可传多少坐标，不能直接换算成任务有效信息量。[图模型源码](#graph-source)

### MR　每轮重读原题，末端可以看整个前缀

对有 \(H\) 个操作的题，输入为 `[初态, 操作1, …, 操作H, EQ]`。代码中的真实长度 \(n=H+1\) 不含 `EQ`。设整列输入嵌入为 \(E(x)\)，整列可变状态从零开始，每轮计算

\[
H_{t+1}=\mathrm{LayerNorm}\!\left(F_\theta(H_t+E(x))\right).
\]

\(F_\theta\) 是三层因果 Transformer，宽 256，每层两头。三层各有自己的参数，**同一组三层参数跨轮复用**。注意力在位置之间读信息，MLP 对当前位置收到的信息做非线性变换，残差保留此前表示。没有显式位置或轮次嵌入，因果遮罩仍决定哪个位置能看到哪些前缀。默认每题跑 \(n\) 轮，在该题的 `EQ` 处用独立线性头做全词表读出，只对正确终态计算交叉熵，使用完整 BPTT。

**以三个操作为例。** 模型处理五个位置，运行四轮，训练只要求第四轮 `EQ` 答对。可能由 `EQ` 逐次取操作并维护累积值，也可能由不同输入位置先形成前缀或片段表示、再由 `EQ` 汇总。`EQ` 第一轮就看得到所有原始操作，结构没有规定“第 \(t\) 轮恰好读到第 \(t\) 个操作”。`EQ` 可在下一轮读自己，但前面的操作位置永远读不到它。因而只换 `EQ` 可以研究答案位置受损后的续算；若要研究错误向后续操作位置传播，需要选择更靠前的因果位置。文献中的机制是提出候选的依据，复现模型的实际执行仍需测量。[MR 源码](#mr-source) · [Beyond the Training Horizon](https://arxiv.org/abs/2609.33144)

## 三、五项任务分别怎样算，值得研究什么？ <a id="tasks"></a>

### 1. 带权最短路　节点写下的旧距离是否仍值得相信？

**当前任务。** 无障碍、四邻接、无向方格，边权为 1–3，源点随机选且距离固定为 0。其余节点以无穷大开始。参考算法每轮同步更新
\[
d_t(i)=\min\bigl(d_{t-1}(i),\ \min_{j\sim i}[d_{t-1}(j)+w_{ji}]\bigr).
\]
标签是至多走 \(t\) 条边的最小费用；跨所有轮和非源节点计算距离类别交叉熵。默认 \(4\times4\)，8 轮，词表含 0–63 和无穷大。

**手算与网络计算。** 小方格有两条从 \(s\) 到 \(v\) 的路：经 \(a\) 两段权重是 3、3，经 \(b\) 是 1、2。第一轮 \(a=3,b=1,v=\infty\)，第二轮 \(v=\min(\infty,6,3)=3\)。网络看到的是邻居向量和边权嵌入，注意力可以偏向较好的候选，MLP 可学习把距离和边权组合成结果类别。代码里的 `relax` 用来生成和检查标签；模型前向没有调用它，也没有内置整数加法或取最小值。[生成器与损失](#graph-source)

**设计分歧。** 如果把已正确的 \(v=3\) 改成 1，即便两个父候选都正确，标准更新也会继续保留 1。把 3 改成 6 却可能被下一轮的正常松弛直接修好。应区分**过高、低于当轮参考、低于最终最优、有限与无穷互换**，尤其留意“低于当轮参考但恰好等于未来真值”。当前注错允许上述多种情况，按接收节点当轮正确、供受体读出不同筛选。检查对旧值的复用时，可在同一局部图和相同邻居状态上比较这些不同干预，并测干净例中切断旧值和切断邻居消息的影响。一步邻居重算本来就便宜，所以修好单点并不能单独证明模型学了廉价校验。

**OOD 与代价。** 可从边长 4 训练、6 开发、8 最终测试起步，固定边权分布。对同一尺寸扫轮数；对不同尺寸同时记录参考算法在该预算下已有多少节点达到最终距离。4×4 的理论最终距离上界为 \(2(4-1)\times3=18\)。较大图中输出类别仍在模型词表内，也可能从未在训练中成为正标签。分开报告值域内／外、发生更新的节点、整图首次解出及随后失解。若较大图掉点，只看总体节点准确率无法确定原因。

### 2. 带提示图着色　消除冲突时，能否保留已完成的工作？

**当前任务。** 先种植一组平衡颜色，只在异色间连边，并补边保证连通。模型只接收边、提示、随机优先数和自由节点的 UNKNOWN 初态。默认 10 个节点、3 色、额外连边概率 0.25、3 个提示、5 轮。模型每轮都给自由点输出颜色。对至少含一个自由端点的边 \((i,j)\)，损失取 \(\sum_c p_i(c)p_j(c)\) 的平均，即独立按两端预测采样时同色的概率；提示端以确定颜色计。种植解用于造题和诊断，训练接受任何满足提示的合法着色。[着色源码](#graph-source)

**手算与网络计算。** 若一个自由点 \(u\) 的邻居都为红色，它取蓝、绿都可以，取红才会冲突。一个注意力头可以读邻居颜色，另一个可以读邻居的优先数；MLP 可据此重排颜色偏好。相邻两点同时改色可能把冲突搬到别处；固定优先数允许它们作出不对称选择。使用这些信息的具体方式仍是待测机制。

**设计分歧。** “改了颜色”“局部冲突消失”“整图合法”是三个不同事件。当前图内接收节点原本无邻接冲突，供体颜色会引入冲突；该图在别处仍可能有冲突。适合的对照是对同一合法着色和同一节点分别测试保持原色、换成另一合法色、换成冲突色，并同时量化目标点、邻居和整图。现有 `local-color` 可做这种**符号重启**诊断，连续侧也从符号嵌入起步。要检验自然运行形成的隐藏状态，可运行 `--probe natural-color`，对合法自然轨迹做配对整槽干预。无合法备选色的图不能进入合法改色的配对分母。[局部修补评估](#graph-source)

**OOD 与代价。** 先在相同底图、相同优先数上把提示从 3 个降到 2 个或 1 个，保持尺寸和色数固定。线索减少既减少已知信息，也增加合法解，难度方向交给开发题验证。扩图作为另一轴。报告整图合法率、冲突边率、已解后失解率，诊断中加改色节点数。若 D 消除了同样多的冲突，却经常改写无关区域，这也是信息契约的变化。

### 3. 模多项式迭代　错误消失是重新算对，还是运算本身将差异抹去？

**当前任务。** \(s_k=(s_{k-1}x_k+1)\bmod M\)，非零乘数均匀抽样，模数有 11、19、25、29、30、35、40、50。模型看到初态和乘数 token，生成器保留完整轨迹，训练只取最后一个余数。模 11 时 \(2\xrightarrow{\times3+1}7\xrightarrow{\times2+1}4\xrightarrow{\times4+1}6\)。如果在倒数第二步把 4 改为 5，沿同一后缀就得到 10。[多项式源码](#sequence-source)

**Transformer 可以怎样算。** MR 可以学习“当前余数 × 接下来乘数”对应的有限状态转移。还有另一种与数学结构相容的计算：一段操作对应仿射映射 \(s\mapsto as+b\bmod M\)，相邻片段可先组合再用于初态。因此，即使模型做对长题，也不能仅凭终点假定 `EQ` 逐轮保存单个余数。可以在开发集区分“同一前缀接不同后缀”和“同一后缀接不同前缀”，检查哪一轮、哪个位置受何者影响，再决定在哪里注错。

**关键对照。** 两个中间状态的差经后缀变成 \(\Delta_{\mathrm{final}}=\Delta_{\mathrm{now}}\prod_j x_j\bmod M\)。模 11 时每个非零乘数都可逆，错误若按同一后缀忠实传递就会改变终点。模 30 时状态 1 和 7 遇到乘数 5 都得到 6，后续答对不需要修复。可先用 `poly-11` 使恢复诊断易解释，再用复合模数区分“后缀会合流／不会合流”的事件。模 11 上恢复正确仍允许模型重读原始输入重算。OOD 主轴是同一模数内延长序列。

### 4. 有限状态函数复合（FSC）　学到了函数表，还是会把它持续用对？

**当前任务。** 给初态 \(s_0\) 和函数编号 \(f_1,\ldots,f_H\)，答案为 \(f_H(\cdots f_1(s_0))\)。生成器固定一张表，训练和评估从同一张表抽新题，表随 checkpoint 保存。状态数 16/32、函数数 8/16、双射比例 0.5/1 共八种配置。输入只给函数编号和初态。转移表由生成器持有，网络需要从样本中学会使用这些编号。[FSC 与采样源码](#sequence-source)

**手算与网络计算。** 玩具表用 4 个状态演示顺序：若 \(a=[1,2,3,0]\)，\(b=[0,2,1,3]\)，从 0 先做 \(a\) 再做 \(b\) 得 2，交换顺序得 1。注意力可以选择本轮要用的函数 token，MLP 可以把函数编号和已编码的当前状态映射到下一状态。模型也可能在操作位置保存前缀结果。设计按频率配平的反序题，能测出是否利用顺序；短题的一步映射准确率与长题的终点准确率一起看，能帮助区分单个映射尚未学会和多次复合失效。

**设计分歧。** 首批可用 `fsc-s16-f8-a100`；所有操作均双射，两个不同状态经同一后缀仍然不同。切换到半双射表时，对每对实际供受体用参考表逐步执行后缀，记录是否在终点合流。后缀含非双射并不意味着这对状态一定合流。换一张函数表会改变编号的语义；若要研究跨表稳定性，应在每张表内分别训练一对 C/D，再比较效应。纯长度 OOD 固定原表。

### 5. 知识图谱关系遍历（KG）　模型如何利用关系序列，换入的实体还能继续走吗？

**当前任务。** 100 个实体。每类关系底层是一张实体排列，每个实体只允许其中若干关系作为出边，生成器只采样合法路径。模型只收到起始实体和一串关系编号，推理时没有可供 Transformer 查询的邻接表。六组（关系数，出度）为 (10,5)、(10,10)、(20,5)、(20,10)、(8,8)、(12,12)。因此这项任务外形像图遍历，实际模型走的是序列 MR。[KG 与采样源码](#sequence-source)

**手算与网络计算。** 设合法路径是 \(A\xrightarrow{r}C\xrightarrow{t}D\)。模型可能从权重中取出“对 \(A\) 用 \(r\) 得 \(C\)”，再结合 token \(t\) 更新到 \(D\)。注意力负责取题里的关系或内部状态，具体实体转移没有硬编码在前向里。若把中间实体换成 \(B\)，而 \(B\) 没有 \(t\) 出边，接收到的是**无法合法延续的状态**；若 \(B\) 也有 \(t\) 出边，则两条路径都可继续，但由于 \(t\) 是排列，终点不同。

**设计分歧。** 首批可用 `kg-r8-d8`，此时所有后缀对所有实体合法。要看模型是否利用合法性，再进 `kg-r10-d5` 等稀疏图，代码按整个剩余后缀是否可走分组并计数。若需进一步定位最早断边，可逐步检查参考转移。只查底层排列、不查 `allowed` 会把没有出边的关系也算作合法。稀疏图有一个额外的信息来源：后续关系 token 本身就可能排除某些当前实体，而 `EQ` 从第一轮就能看到它们。全出度对照或匹配后缀合法性的题对，可帮助判断收益是否依赖这条线索。

## 四、怎样从现象推进到机制？ <a id="study"></a>

### 训练、干预与数据

| 决定 | 第一批建议 | 需要保留的解释边界 |
|---|---|---|
| C/D 对照 | 图任务沿用各自图骨干；三个序列任务用同一个 MR 配置。在每项任务内从头配对初始化，固定题目流、监督、优化器、步数和轮数。若改用共同检查点分叉，单列为“已有能力之后加入纠错”。 | 图任务的逐轮标签、着色的逐轮约束损失、序列任务的纯终局监督分别保留。五个任务不必共享同一种损失或注错率。 |
| 图任务 D | 每批选一个非末轮边界，每图默认以 0.5 概率申请替换一个随机自由节点。默认供体来自同批另一图的同槽位，可选异图任意自由槽、要求供体在自身题上也正确，以及最短路错型过滤。连续换整向量，离散换符号。 | 记录各轮请求、可用、实际替换和读出改变数。整槽可能夹带另一题的上下文。高斯对照的语义剂量以扰动后实际读出计算。 |
| MR 的 D | 同一任务表、同长度异题，先按第 k 步参考状态和接收题后缀逐对过滤。语义替换要求不同前缀状态、后缀合法且两个状态不会在接收题终点合流。训练默认还要求两端原生读出与参考状态一致，再以 0.25 概率申请一次整槽替换；实际执行需有合格供体。 | 默认 `prefix_pos` 是可运行的起点。实际承载哪个中间量，须用三终点探针验证。训练目标一直是原接收题终点。逐 100 个训练步、逐注入轮次记录请求、覆盖、执行和可续算轮数。 |
| OOD 与预算 | MR 训练默认长度课程上限从 3 逐渐到 12。示例协议可在独立开发流看 ID 长度 8、12 和轻度 OOD 15、16，最终题流看 ID 及 20、30；以实际见过的最大长度为准。主预算 \(T=n\)，另在同一长度改变 \(T\)。两图任务分别用前述尺寸／线索控制。 | `dev/test` 是独立随机流，难度由长度或造图参数另定。锁定正式测试前，在开发数据上判断天花板、地板和 ID 拟合程度。配对相同题目和任务表。 |
| 指标与代价 | 主指标用干净 OOD 的题级成功率和 D−C 百分点差；最短路整图全对、图着色整图合法、MR 终点答对。逐种子报告，开发筛选后用多组配对种子（如 3 组起）确认。另列干净 ID、注错恢复、失解、训练开销和可观察的轮数。 | 记录每档题数、预算和干预分母。固定轮数、固定形状的普通 Transformer 即使行为更有选择，也执行同一套算子；省 FLOPs 需要实测或明确的早停机制。 |
| 诊断对照 | 同读出／参考同状态替换与按槽范数缩放的高斯噪声已可配置。是否纳入正式比较以及如何匹配实际剂量，由实验协议决定。各线使用可比调参预算。 | 同读出整槽也可能改变进度或置信度，是“异源状态”的对照。若 C/D 无差距，报告该任务、规模、预算和剂量；可以在开发集研究原因。 |

**梯度与三种注错不能混为一个实验。** BFS 在连续槽的显式 `parent/reach` 上改值后 detach，同址隐藏向量仍能传递；图任务整槽替换会同时删除原写入在该址的前向和后续直接梯度，供体 detach，其他槽仍可学习。图任务的替换发生在本轮 logits 已产生以后，因此本轮原写入仍受自己的损失约束。若 MR 在 `EQ` 做整槽替换，终局损失不能沿被覆盖的旧 `EQ` 回传，但可通过保留的前缀位置训练写入。给 MR 加显式状态头、改为逐轮监督或专门定义可分割的语义子空间，都会改变原实验，应作为独立决定。[BFS 正式实现](https://github.com/WhenYouSingThatSong/algorithmic-generalization-transformer-architectures/blob/9741242cc86a6161e2c2def86ed55b472f802380/bfs_2x2_v1/models/corruption.py) · [自纠错训练的方法来源](https://arxiv.org/html/2510.14095v1)

### 已实现的评估及其分母

每份评估 JSON 都记录 `probe` 和 `perturbation`。图任务 `eval --probe swap` 对所有 checkpoint 默认执行语义替换，按评估命令独立设定概率、边界和供体条件。高斯与同读出对照可用 `--swap-mode` 选择。图着色只接受 `error_mode=any`；两个模型在同一批语义错误上的差异可从 `paired-swap --compare` 的共同事件分母读取。

| 任务或入口 | 取哪些事件，结果怎样读 |
| --- | --- |
| 最短路干净评估 | 每轮分别读出到当轮参考的节点准确率，以及到**最终距离**的整图全对率。按训练尺寸的理论界和训练中实际受监督的标签频次，分别拆节点和整图。`--min-frequency` 默认 1，可提前指定更高阈值。整图入组要求每个自由点的最终真值标签都入组。理论值域外与词表外是不同条件；训练稀有类别也可能猜对。旧权重缺少标签频次时只给可计算的分层。 |
| 最短路干预评估 | `swap` 把同一批题的干净与受损轨迹逐轮配对。仅在实际替换的图上，拆出受损点、一跳自由邻居及其余自由点，对照当轮真值，记新增错误与消失错误。换高、低于当轮、低于最终最优、跨无穷大均有计数；低于最终最优属于低于当轮的子集。分区统计描述传播范围，不能由此估出所有一步修复无解事件的比例。 |
| 图着色自然态探针 | `natural-color` 在整图已合法的自然轨迹上预抽一个自由点。只有同一节点同时找到“另一合法色”和“邻居冲突色”的合法图供体，才进入三臂共同分母。完整保留原轨迹为基准，另两臂各替换整个向量。观察目标当前颜色是否保持、局部是否合法、无关自由点相对干净轨迹的改色数及整图合法率。原有 `local-color` 继续支持符号重启。 |
| 两图任务 C/D 配对 | `paired-swap` 或 `natural-color` 可带 `--compare`。分别给每个模型的覆盖率。共同组进一步要求同题、同轮、同接收槽位和旧值、同一供体图及槽位、同一新值。各模型取自己的自然向量。共同覆盖为零时，没有可估计的配对恢复率。 |
| 三个 MR 任务 | `eval --trajectory` 逐长度及轮数预算给出终点准确率、首次答对以及随后失解。`probe` 在不同轮次、位置读取参考前缀，并构造三终点题对。模型终点分别归入接收题原终点、供体题终点、反事实终点、其他。报告各自计数，以及前三种终点相对未替换时的平均概率变化。分别统计全部实际交换、以及交换前供受体均答对的子集。 |

**三终点例子。** 模 11 中，接收题从 1 出发，乘数为 3、4，前缀值 4，终点 6。供体题从 2 出发，乘数为 2、2，前缀值 5，终点 0。把供体前缀值 5 交给接收题的剩余乘数 4，得到反事实终点 10。若用了相同后缀，供体终点会和反事实终点重合。本实现要求三个终点两两不同。训练一般语义交换只要求换入状态会改变接收题的参考终点，形成三终点属于机制探针额外加的条件。

**MR 剂量怎么读。** `after_round` 从 1 开始；一个样本的可用轮数必须严格大于该边界。变长训练从各样本真实长度取预算。显式固定预算时，共用该预算。原输入嵌入和已经完成的短样本始终原样保留。`--site eq|prefix_pos|prefix_slice` 选择答案位置、单个前缀位置或截至指定位置的前缀片段；`--position` 是 token 下标，`--prefix-step` 是参考算法步数。前缀片段会一次覆盖多个槽。默认 D 使用原生读出筛选，两端读对参考前缀才有资格。模型训练早期可能一次也换不到，可从 `interventions`、`by_training_window` 直接核对。显式 `--no-require-decoded` 只用参考算法配对，需单独报告。

**构造题的命中率与训练覆盖。** `constructed_pairs` 计人为构造的同长度三终点题对；`natural_training_pool` 在另抽的混合长度批中，按指定候选位点和 checkpoint 的原生读出要求估算语义训练供体覆盖；`natural_three_endpoint_pool` 在该混合批另加三终点条件及探针所选读出过滤。探针可用 `--require-decoded` 同步收紧构造题和三终点池。人工构造的样本数不进入自然训练覆盖率的分母。稀疏 KG 排除非法后缀，非双射 FSC 与复合模数排除终点自然合流；分母和排除计数保留在报告中。

### 第一批开发题先检验什么？

**当前阶段。** 实现提交 `185dfe1` 已通过工程验收。正式比较前，两图任务可以在开发题上分别测 C/D 的干净整图成绩和配对干预。三个 MR 任务还需要校准交换的位置和轮次。默认训练在位置 1 要求双方的原生读出都命中第 1 步状态，但唯一直接监督读出的位置是末轮 `EQ`。晚轮交换若落在已把结果传走的位置，即使成功替换也可能对终点影响很小。这两点分别需要实际剂量和三终点结果来判断，整个训练期的替换率仍待实测。

MR 的 `late` 选批内最长题倒数第一处交接边界，只有当批最长的题还有续算机会。随机边界也偏向让长题存活。训练先看各百步窗口的实换数；开发探针分别看原生读出、自然混合批供体覆盖，以及双方原题都答对时的反事实终点变化。比较两个供体池时先核对各自的读出过滤开关。若读出覆盖低而未加该过滤的交换仍稳定引向第三终点，可将按参考轨迹配对列为 D 的候选条件。若差异尚不能定位，就保留多种解释。五项任务各自的第一批读数与分母见[任务与模型说明](tasks.md)。

### 怎样区分机械重算和带校验的选择性重算？

以最短路单点为例，固定原图，在同一轮保存一份自然状态。先看两组配对轨迹：一份旧值与邻居证据相容，另一份换入不相容旧值。分别干预“来自旧值的读取”和“来自可重建该值的邻居的读取”，测下一轮到终点的正确性，以及无关节点的保持率。干净与冲突两种情况下都强依赖邻居、对旧值都不敏感，支持普遍依赖上游重算。干净时对旧值敏感、冲突时对邻居更敏感，支持**按状态切换信息来源**。进一步称为“校验”，还要检验哪条可比较的依据触发了切换，以及保持依据一致但改动干扰线索时是否仍然如此。发现两份信息不一致、判断哪一份可信、恢复原值，分别需要不同的依据。对连续状态，阻断某槽会连带去掉多种信息，宜用匹配替换和单独的无伤害对照。以上都是候选干预，没有在这五项任务上得到机制结论。

从信息契约的三端看，**找到并读取**要比较下一轮对哪些节点、操作位置或旧值有因果依赖；**解释并使用**要比较同一可读值放进一致／冲突上下文后会不会引起不同更新；**写回并保留**要检验先前状态中留下的差异在随后计算里是否真的有用。只从一处读出某个变量，最多说明信息可访问。要主张写回改变，可在同一个已训练模型内，匹配当前读出、改变先前写入所含的候选依据，再观察后续使用；分别对 C/D 重复。跨独立模型直接交换隐藏向量还需处理坐标不对齐。若始终能低成本重读完整来源，实验可能只能识别信息依赖，无法识别是否有专门的“校验步骤”。

**正式实验需要另行确定。** 五个 C/D 实现和诊断可独立使用。正式运行前可在独立开发题上选定注错位点、实际剂量、ID 与 OOD 尺度、轮数预算和主要指标，再锁定最终题集。工程验收只检验接口、参考算法和计数。

<a id="source"></a>

## 附录　可独立转发的源码快照

下列源码包含两个实际运行入口、项目内依赖、YAML 预设和两组任务测试。按文件标题重建目录即可复核。Python 环境需要 PyTorch（含 scaled dot-product attention 和 scatter_reduce）及 PyYAML。

| 阅读入口 | 内容 |
| --- | --- |
| [GraphLoop](#graph-source) | 模型、任务、监督、整槽训练、区域分层与共同事件配对 |
| [三种序列任务](#sequence-source) | 任务库、采样、固定转移表与参考轨迹 |
| [MR 训练和探针](#mr-source) | 冻结边界、供体筛选、三终点和真实混合批覆盖 |
| [任务测试](#tests-source) | 图与序列任务的边界条件、参考算例和梯度测试 |

在仓库根目录运行。训练输出目录需为新目录。例中的三步预算用于检查入口。

```powershell
python PLAN-012/graph_tasks/run.py train --task path --training normal --steps 3 --output tmp/path-c
python PLAN-012/graph_tasks/run.py train --task path --training self_correction --steps 3 --output tmp/path-d
python PLAN-012/graph_tasks/run.py eval tmp/path-d/model.pt --size 6 --rounds 12 --min-frequency 10 --probe swap --split dev
python PLAN-012/graph_tasks/run.py eval tmp/path-c/model.pt --compare tmp/path-d/model.pt --probe paired-swap --error-mode below_optimal
python PLAN-012/graph_tasks/run.py train --task coloring --training normal --steps 3 --output tmp/color-c
python PLAN-012/graph_tasks/run.py train --task coloring --training self_correction --steps 3 --output tmp/color-d
python PLAN-012/graph_tasks/run.py eval tmp/color-c/model.pt --compare tmp/color-d/model.pt --probe natural-color --after-round 3
python PLAN-012/beyond_tasks/run.py list
python PLAN-012/beyond_tasks/run.py train --task poly-11 --mode mr --training normal --steps 3 --output tmp/poly-c
python PLAN-012/beyond_tasks/run.py train --task poly-11 --mode mr --training self_correction --steps 3 --output tmp/poly-d
python PLAN-012/beyond_tasks/run.py eval tmp/poly-d/model.pt --lengths 3 6 --rounds 3 6 --trajectory --split dev
python PLAN-012/beyond_tasks/run.py probe tmp/poly-c/model.pt --length 6 --prefix-step 2 --sites eq prefix_pos --positions 1 2 --after-round 2 3
```

FSC 和 KG 使用相同的序列命令，将任务名替换为 `fsc-s16-f8-a100`、`kg-r8-d8` 或其他已注册预设，使用独立输出目录即可。仓库 30 项 CPU 单元测试通过，含着色错型校验和评估扰动独立于 checkpoint 的回归测试。五项任务均完成 C/D 短训练、回载和诊断。Beyond 全部 22 个预设还用默认严格读出条件完成小模型 C/D 两步训练与两个长度的评估。另在三个任务族及稀疏 KG 上放宽读出条件，确认实际发生交换时的训练与探针链路；严格条件筛选逻辑有单独测试。正式训练与干净 OOD 泛化收益均需独立测量。

<!-- source-appendix -->

<a id="graph-source"></a>

### GraphLoop

#### `PLAN-012/graph_tasks/__init__.py`

```python
"""Size-independent iterative shortest-path and graph-coloring tasks."""
```

#### `PLAN-012/graph_tasks/common.py`

```python
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Graph:
    neighbors: Tensor  # [batch, nodes, degree]; padding has weight zero
    weights: Tensor
    initial: Tensor    # initial node symbols
    fixed: Tensor      # immutable sources or color clues
    priority: Tensor   # random per-node priority for coloring, zero for paths

    def gather(self, x: Tensor) -> Tensor:
        rows = torch.arange(x.size(0), device=x.device)[:, None, None]
        return x[rows, self.neighbors]

    def decode(self, logits: Tensor) -> Tensor:
        return torch.where(self.fixed, self.initial, logits.argmax(-1))


@dataclass(frozen=True)
class Instance:
    graph: Graph
    solution: Tensor       # final distances or one valid coloring, for evaluation
    trace: Tensor | None   # canonical synchronous labels exist only for paths


def ratio(correct: int, total: int):
    return correct / total if total else None
```

#### `PLAN-012/graph_tasks/model.py`

```python
from dataclasses import dataclass

import torch
from torch import nn

from .common import Graph


@dataclass(frozen=True)
class ModelConfig:
    width: int = 64
    heads: int = 4
    continuous_gradient: str = "full"
    layers: int = 1

    def validate(self):
        if min(self.width, self.heads, self.layers) < 1 or self.width % self.heads:
            raise ValueError("width and heads must be positive, with width divisible by heads.")
        if self.continuous_gradient not in ("full", "detach"):
            raise ValueError("continuous_gradient must be full or detach.")


class NeighborhoodBlock(nn.Module):
    def init_block(self, d, heads):
        self.norm = nn.LayerNorm(d)
        self.attention = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.out_norm = nn.LayerNorm(d)

    def local_update(self, graph, x, edge, padding):
        b, n, d = x.shape
        node = self.norm(x)
        messages = graph.gather(node) + edge
        keys = torch.cat((node.unsqueeze(2), messages), dim=2).flatten(0, 1)
        query = node.reshape(b * n, 1, d)
        update, _ = self.attention(query, keys, keys, key_padding_mask=padding, need_weights=False)
        state = x + update.reshape(b, n, d)
        return self.out_norm(state + self.ffn(state))


class GraphLoop(NeighborhoodBlock):
    """One neighborhood exchange per layer; the same stack is reused each round."""
    def __init__(self, task, cfg: ModelConfig):
        super().__init__()
        cfg.validate()
        d = cfg.width
        self.gradient = cfg.continuous_gradient
        self.value = nn.Embedding(task.vocab + int(task.kind == "coloring"), d)
        self.fixed_role = nn.Embedding(2, d)
        self.priority = nn.Linear(1, d, bias=False)
        self.edge = nn.Embedding(task.edge_max + 1, d)
        self.init_block(d, cfg.heads)  # original first-layer state_dict names
        self.readout = nn.Linear(d, task.vocab)
        self.extra_layers = nn.ModuleList()
        for _ in range(1, cfg.layers):
            block = NeighborhoodBlock()
            block.init_block(d, cfg.heads)
            self.extra_layers.append(block)

    def step(self, graph, x, edge, padding):
        x = self.local_update(graph, x, edge, padding)
        for block in self.extra_layers:
            x = block.local_update(graph, x, edge, padding)
        return x

    def forward(self, graph: Graph, rounds, channel, intervention=None, start=None):
        if channel not in ("discrete", "continuous") or rounds < 1:
            raise ValueError("Use discrete or continuous and at least one round.")
        anchor = self.fixed_role(graph.fixed.long()) + self.priority(graph.priority.unsqueeze(-1))
        initial = self.value(graph.initial)
        carry = initial if start is None else self.value(torch.where(graph.fixed, graph.initial, start))
        edge = self.edge(graph.weights)
        visible_self = torch.zeros_like(graph.fixed[..., None])
        padding = torch.cat((visible_self, graph.weights == 0), dim=-1).flatten(0, 1)
        outputs = []
        for t in range(1, rounds + 1):
            write = self.step(graph, anchor + carry, edge, padding)
            logits = self.readout(write)
            outputs.append(logits)
            if t == rounds:
                break
            swap = None
            inject = intervention is not None and t == intervention.after_round
            if channel == "discrete" or inject:
                ids = graph.decode(logits)
                if inject:
                    swap = intervention.plan(ids)
            if channel == "discrete":
                carry = self.value(ids if swap is None else swap.replace(ids))
            else:
                carry = write.detach() if self.gradient == "detach" else write
                if swap is not None:
                    carry = swap.replace(carry)
            if inject and hasattr(intervention, "observe"):
                with torch.no_grad():
                    after = graph.decode(self.readout(carry)) if channel == "continuous" else swap.replace(ids)
                    intervention.observe(ids, after)
            carry = torch.where(graph.fixed[..., None], initial, carry)
        return torch.stack(outputs)
```

#### `PLAN-012/graph_tasks/path.py`

```python
"""Positive integer single-source shortest paths on an undirected weighted grid."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .common import Graph, Instance, ratio


@dataclass(frozen=True)
class WeightedPath:
    edge_max: int = 3
    max_distance: int = 63
    kind = "path"

    @property
    def vocab(self):
        return self.max_distance + 2  # 0..max_distance and infinity

    @property
    def infinity(self):
        return self.max_distance + 1

    def distance_bound(self, size):
        return 2 * (size - 1) * self.edge_max

    def validate(self, size):
        if size < 2 or self.edge_max < 1 or self.max_distance < self.distance_bound(size):
            raise ValueError("Need side >= 2, positive weights and max_distance >= 2*(side-1)*edge_max.")

    def sample(self, size, rounds, batch_size, rng):
        self.validate(size)
        device = rng.device
        nodes = torch.arange(size * size, device=device).view(size, size)
        neighbors = torch.stack([nodes.roll(1, 0), nodes.roll(-1, 0),
                                 nodes.roll(1, 1), nodes.roll(-1, 1)], dim=-1)
        weights = torch.zeros((batch_size, size, size, 4), dtype=torch.long, device=device)
        vertical = torch.randint(1, self.edge_max + 1, (batch_size, size - 1, size), generator=rng, device=device)
        horizontal = torch.randint(1, self.edge_max + 1, (batch_size, size, size - 1), generator=rng, device=device)
        weights[:, 1:, :, 0] = weights[:, :-1, :, 1] = vertical
        weights[:, :, 1:, 2] = weights[:, :, :-1, 3] = horizontal
        source = torch.randint(size * size, (batch_size, 1), generator=rng, device=device)
        fixed = nodes.reshape(1, -1) == source
        initial = torch.where(fixed, 0, self.infinity)
        graph = Graph(neighbors.reshape(1, -1, 4).expand(batch_size, -1, -1),
                      weights.flatten(1, 2), initial, fixed, torch.zeros_like(initial, dtype=torch.float))
        solution, trace = self.oracle(graph, rounds)
        return Instance(graph, solution, trace)

    def relax(self, graph, dist):
        candidates = graph.gather(dist) + graph.weights
        best = candidates.masked_fill(graph.weights == 0, self.infinity).amin(-1)
        return torch.minimum(dist, best)

    def oracle(self, graph, rounds):
        # Positive weights imply a simple optimal path of at most N-1 edges.
        dist = graph.initial
        history = []
        for _ in range(dist.size(1) - 1):
            update = self.relax(graph, dist)
            if len(history) < rounds:
                history.append(update)
            if torch.equal(update, dist):
                break
            dist = update
        history.extend([dist] * (rounds - len(history)))
        return dist, torch.stack(history)

    def loss(self, logits, instance):
        free = (~instance.graph.fixed).expand_as(instance.trace)
        return F.cross_entropy(logits[free], instance.trace[free])

    def donor_ok(self, instance, t, ids, rows, slots, options):
        truth = instance.trace[t - 1, rows, slots, None]
        return (ids[rows, slots, None] == truth) & (options != truth)

    def round_counts(self, instance, t, ids, prev):
        graph = instance.graph
        previous_truth = graph.initial if t == 0 else instance.trace[t - 1]
        truth = instance.trace[t]
        free = ~graph.fixed
        finite = free & (truth != self.infinity)
        infinite = free & (truth == self.infinity)
        changed = (truth != previous_truth) & free
        previous_ok = prev == previous_truth
        usable = previous_ok & (graph.gather(previous_ok) | (graph.weights == 0)).all(-1)
        ready = changed & usable
        correct = ids == truth
        threatened = free & (self.relax(graph, prev) != truth)
        return dict(nodes=free.sum().item(), correct=(correct & free).sum().item(),
                    finite_nodes=finite.sum().item(), finite_correct=(correct & finite).sum().item(),
                    infinity_nodes=infinite.sum().item(), infinity_correct=(correct & infinite).sum().item(),
                    final_distance_correct=(ids.eq(instance.solution) & free).sum().item(),
                    oracle_at_final_distance=(truth.eq(instance.solution) & free).sum().item(),
                    updates=changed.sum().item(), updates_correct=(changed & correct).sum().item(),
                    ready_updates=ready.sum().item(), ready_updates_correct=(ready & correct).sum().item(),
                    threatened=threatened.sum().item(), threatened_correct=(threatened & correct).sum().item(),
                    previously_wrong=(free & ~previous_ok).sum().item(),
                    previously_wrong_now_correct=(free & ~previous_ok & correct).sum().item())

    def scores(self, c):
        return dict(step_accuracy=ratio(c["correct"], c["nodes"]),
                    finite_step_accuracy=ratio(c["finite_correct"], c["finite_nodes"]),
                    infinity_step_accuracy=ratio(c["infinity_correct"], c["infinity_nodes"]),
                    final_distance_accuracy=ratio(c["final_distance_correct"], c["nodes"]),
                    oracle_final_distance_fraction=ratio(c["oracle_at_final_distance"], c["nodes"]),
                    update_accuracy=ratio(c["updates_correct"], c["updates"]),
                    update_accuracy_given_correct_inputs=ratio(c["ready_updates_correct"], c["ready_updates"]),
                    correct_given_threatened=ratio(c["threatened_correct"], c["threatened"]))
```

#### `PLAN-012/graph_tasks/coloring.py`

```python
"""Connected planted k-colorable graphs. Every proper extension of the clues is valid."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .common import Graph, Instance, ratio


@dataclass(frozen=True)
class Coloring:
    colors: int = 3
    edge_probability: float = 0.25
    clue_fraction: float = 0.3
    kind = "coloring"
    edge_max = 1

    @property
    def vocab(self):
        return self.colors  # UNKNOWN is input-only

    def validate(self, size):
        if not 2 <= self.colors <= size or not 0 <= self.edge_probability <= 1 or not 0 <= self.clue_fraction < 1:
            raise ValueError("Need 2 <= colors <= nodes, edge_probability in [0,1], clue_fraction in [0,1).")

    def sample(self, size, rounds, batch_size, rng):
        self.validate(size)
        device = rng.device
        def random(*shape):
            return torch.rand(shape, generator=rng, device=device)

        # Balanced hidden classes; every non-root vertex has a possible earlier
        # parent of another color. Only the public edges and clues enter the model.
        order = random(batch_size, size).argsort(-1)
        palette = random(batch_size, self.colors).argsort(-1)
        ordered_colors = palette[:, torch.arange(size, device=device) % self.colors]
        solution = torch.empty_like(order).scatter_(1, order, ordered_colors)
        distinct = solution.unsqueeze(1) != solution.unsqueeze(2)
        upper = (random(batch_size, size, size) < self.edge_probability).triu(1) & distinct
        edges = upper | upper.transpose(1, 2)
        rows = torch.arange(batch_size, device=device)[:, None]
        earlier = torch.ones((size, size), dtype=torch.bool, device=device).tril(-1)
        permitted = earlier & (ordered_colors[:, :, None] != ordered_colors[:, None, :])
        parent_rank = random(batch_size, size, size).masked_fill(~permitted, -1).argmax(-1)[:, 1:]
        parent, child = order.gather(1, parent_rank), order[:, 1:]
        edges[rows, parent, child] = True
        edges[rows, child, parent] = True
        degree = int(edges.sum(-1).max())
        weights, neighbors = edges.long().topk(degree, dim=-1)
        clues = min(size - 1, int(size * self.clue_fraction))
        fixed = random(batch_size, size).argsort(-1) < clues
        initial = torch.where(fixed, solution, self.colors)
        graph = Graph(neighbors, weights, initial, fixed, random(batch_size, size))
        return Instance(graph, solution, None)

    def used_colors(self, graph, ids):
        counts = ids.new_zeros((*ids.shape, self.colors))
        counts.scatter_add_(-1, graph.gather(ids), graph.weights)
        return counts > 0

    def conflicts(self, graph, ids):
        return ((graph.gather(ids) == ids[..., None]) & (graph.weights != 0)).sum(-1)

    def loss(self, logits, instance):
        # Expected edge violations under independent categorical node predictions.
        g = instance.graph
        probs = logits.softmax(-1)
        clues = F.one_hot(g.initial.clamp_max(self.colors - 1), self.colors).to(probs.dtype)
        probs = torch.where(g.fixed[..., None], clues, probs)
        mutable_edge = (g.weights != 0) & ~(g.fixed[..., None] & g.gather(g.fixed))
        # Move rounds behind nodes for a single batched neighbor gather.
        p = probs.permute(1, 2, 0, 3)
        equal_prob = (p.unsqueeze(2) * g.gather(p)).sum(-1)
        return equal_prob[mutable_edge].mean()

    def donor_ok(self, instance, t, ids, rows, slots, options):
        used = self.used_colors(instance.graph, ids)[rows, slots]
        old = ids[rows, slots, None]
        return ~used.gather(1, old) & used.gather(1, options)

    def round_counts(self, instance, t, ids, prev, *, node_conflicts=None):
        g = instance.graph
        nconf = self.conflicts(g, ids) if node_conflicts is None else node_conflicts
        return dict(edges=int(g.weights.sum().item()) // 2, conflicts=int(nconf.sum().item()) // 2,
                    nodes=ids.numel(), conflicted_nodes=(nconf > 0).sum().item(),
                    graphs=ids.size(0), legal_graphs=(nconf == 0).all(-1).sum().item())

    def scores(self, c):
        return dict(conflict_edge_rate=ratio(c["conflicts"], c["edges"]),
                    conflicted_node_rate=ratio(c["conflicted_nodes"], c["nodes"]),
                    conflicts_per_graph=ratio(c["conflicts"], c["graphs"]),
                    conflict_free_graph_rate=ratio(c["legal_graphs"], c["graphs"]))
```

#### `PLAN-012/graph_tasks/intervention.py`

```python
"""One simultaneous whole-slot substitution before a following round."""
import torch

from loop_grid.corruption import Swap


class Planned:
    """Replay an already selected event using the model's own natural writes."""
    def __init__(self, swap):
        self.after_round = swap.after_round
        self.swap = swap

    def plan(self, ids):
        return self.swap


class Noise:
    def __init__(self, plan, scale, rng):
        self.requested, self.applied = plan.requested, plan.applied
        self.scale, self.rng = scale, rng

    def replace(self, state):
        if state.ndim != 3:
            raise ValueError("Gaussian control needs continuous feedback.")
        noise = torch.randn(state.shape, generator=self.rng, device=state.device, dtype=state.dtype)
        norm = state.detach().norm(dim=-1, keepdim=True) / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return torch.where(self.applied[..., None], state + noise * norm * self.scale, state)


class Intervention:
    def __init__(self, task, instance, rounds, probability, rng, after_round=None, *, cfg=None):
        if cfg is not None:
            cfg.validate_intervention()
        if rounds < 2 or not 0 <= probability <= 1:
            raise ValueError("A swap requires at least two rounds and a probability in [0,1].")
        if probability > 0 and instance.graph.initial.size(0) < 2:
            raise ValueError("Cross-graph swaps require batch_size >= 2.")
        if after_round is not None and not 1 <= after_round < rounds:
            raise ValueError("after_round must be before the last round.")
        self.after_round = (torch.randint(1, rounds, (), generator=rng, device=rng.device).item()
                            if after_round is None else after_round)
        self.task = task
        self.instance = instance
        self.probability = probability
        self.rng = rng
        self.swap = None
        self.cfg = cfg
        self.errors = {}

    @torch.no_grad()
    def plan(self, ids):
        b, n = ids.shape
        device = ids.device
        fixed = self.instance.graph.fixed
        rows = torch.arange(b, device=device)
        slot_priorities = torch.rand((b, n), generator=self.rng, device=device)
        slots = slot_priorities.masked_fill(fixed, -1).argmax(-1)
        requested = torch.zeros_like(fixed)
        requested[rows, slots] = torch.rand(b, generator=self.rng, device=device) < self.probability
        cross_slot = self.cfg is not None and self.cfg.cross_slot_pool
        if cross_slot:
            donor_rows = rows.repeat_interleave(n).expand(b, -1)
            donor_slots = torch.arange(n, device=device).repeat(b).expand(b, -1)
        else:
            donor_rows = rows.expand(b, -1)
            donor_slots = slots[:, None].expand_as(donor_rows)
        options = ids[donor_rows, donor_slots]
        okay = self.task.donor_ok(self.instance, self.after_round, ids, rows, slots, options)
        cfg = self.cfg
        if cfg is not None and cfg.swap_mode == "same_readout_swap":
            okay = options == ids[rows, slots, None]
            if self.instance.trace is not None:
                okay &= ids[rows, slots, None] == self.instance.trace[self.after_round-1, rows, slots, None]
            else:
                okay &= self.task.conflicts(self.instance.graph, ids)[rows, slots, None] == 0
        if cfg is not None and cfg.require_clean_donor:
            clean = (ids == self.instance.trace[self.after_round-1] if self.instance.trace is not None
                     else self.task.conflicts(self.instance.graph, ids) == 0)
            okay &= clean[donor_rows, donor_slots]
        if cfg is not None and cfg.error_mode != "any":
            old = ids[rows, slots, None]
            if cfg.error_mode == "below_optimal":
                okay &= options < self.instance.solution[rows, slots, None]
            elif cfg.error_mode == "underestimate":
                okay &= options < old
            else:
                okay &= options > old
        okay &= ~fixed[donor_rows, donor_slots] & (donor_rows != rows[:, None])
        self.available = int(okay.any(-1).sum())
        priorities = torch.rand(okay.shape, generator=self.rng, device=device)
        picked = priorities.masked_fill(~okay, -1).argmax(-1)
        donor = torch.zeros_like(ids)
        addresses = torch.zeros_like(ids)
        donor[rows, slots] = donor_rows[rows, picked]
        addresses[rows, slots] = donor_slots[rows, picked]
        applied = requested.clone()
        applied[rows, slots] &= okay.any(-1)
        self.swap = Swap(self.after_round, requested, applied, donor, addresses)
        if cfg is not None and cfg.swap_mode == "gaussian_noise":
            self.swap = Noise(self.swap, cfg.noise_scale, self.rng)
        return self.swap

    @torch.no_grad()
    def observe(self, before, after):
        self.handover_ids = after
        m = self.swap.applied
        self.errors = {"changed_readout": int(((before != after) & m).sum())}
        if self.instance.trace is not None:
            truth = self.instance.trace[self.after_round-1]
            self.errors.update(overestimate=int(((after > truth) & m).sum()),
                               underestimate=int(((after < truth) & m).sum()),
                               below_optimal=int(((after < self.instance.solution) & m).sum()),
                               to_infinity=int(((after == self.task.infinity) & (before != after) & m).sum()),
                               from_infinity=int(((before == self.task.infinity) & (before != after) & m).sum()))
```

#### `PLAN-012/loop_grid/__init__.py`

```python
"""Four matched loop-training conditions on a layered min-plus task."""
```

#### `PLAN-012/loop_grid/corruption.py`

```python
"""A single intervention at a round boundary, shared by both feedback types."""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Swap:
    after_round: int
    requested: torch.Tensor  # Bernoulli draws on eligible slots
    applied: torch.Tensor    # requested slots with an available different-value donor
    donor: torch.Tensor      # batch index of the donor at the same slot address
    donor_slots: torch.Tensor | None = None

    def replace(self, state):
        """Read all donors before writing. Do not backpropagate into another example."""
        slots = torch.arange(state.size(1), device=state.device)
        donor_state = state[self.donor, slots if self.donor_slots is None else self.donor_slots].detach()
        mask = self.applied if state.ndim == 2 else self.applied.unsqueeze(-1)
        return torch.where(mask, donor_state, state)


def plan_swap(graph, targets, cfg, rng):
    device = rng.device
    last_boundary = targets.size(0) - 1
    if cfg.scope == "frontier":
        last_boundary = min(last_boundary, int(graph.layer[-1]))
    boundary = cfg.after_round
    if boundary == "random":
        boundary = torch.randint(1, last_boundary + 1, (), generator=rng, device=device).item()
    eligible = (graph.layer > 0) & (graph.layer <= boundary)
    if cfg.scope == "frontier":
        eligible = graph.layer == boundary

    truth = targets[boundary - 1]
    requested = eligible & (torch.rand(truth.shape, generator=rng, device=device) < cfg.slot_rate)
    # [recipient, donor, slot]. Random priorities choose uniformly among eligible donors.
    different = truth[:, None, :] != truth[None, :, :]
    priorities = torch.rand(different.shape, generator=rng, device=device)
    donor = priorities.masked_fill(~different, -1).argmax(dim=1)
    return Swap(boundary, requested, requested & different.any(dim=1), donor)
```

#### `PLAN-012/graph_tasks/config.py`

```python
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from .coloring import Coloring
from .model import ModelConfig
from .path import WeightedPath


@dataclass(frozen=True)
class Config:
    task: WeightedPath | Coloring
    model: ModelConfig
    size: int
    rounds: int
    steps: int = 100
    batch_size: int = 16
    learning_rate: float = 0.001
    seed: int = 17
    eval_batches: int = 4
    swap_probability: float = 0.5
    swap_after_round: int | None = None
    error_mode: str = "any"
    require_clean_donor: bool = False
    cross_slot_pool: bool = False
    swap_mode: str = "semantic_swap"
    noise_scale: float = 1.0

    def validate_intervention(self):
        if self.swap_mode not in ("semantic_swap", "same_readout_swap", "gaussian_noise"):
            raise ValueError("Unknown swap_mode")
        if self.error_mode not in ("any", "below_optimal", "underestimate", "overestimate"):
            raise ValueError("Unknown error_mode")
        if self.error_mode != "any" and self.task.kind != "path":
            raise ValueError("Coloring requires error_mode='any'; distance filters apply only to paths.")
        if self.error_mode != "any" and self.swap_mode == "same_readout_swap":
            raise ValueError("Distance error filters require a different readout.")
        if not 0 <= self.noise_scale < float("inf"):
            raise ValueError("noise_scale must be finite and nonnegative")
        if not 0 <= self.swap_probability <= 1:
            raise ValueError("swap_probability must be in [0,1]")

    def validate(self):
        self.task.validate(self.size)
        self.model.validate()
        self.validate_intervention()
        if min(self.rounds, self.steps, self.eval_batches, self.batch_size) < 1:
            raise ValueError("Round, step and batch budgets must be positive.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.swap_after_round is not None and not 1 <= self.swap_after_round < self.rounds:
            raise ValueError("swap_after_round must precede the last training round.")

    def as_dict(self):
        data = asdict(self)
        data["task"]["kind"] = self.task.kind
        return data

    @classmethod
    def from_dict(cls, data):
        opts = dict(data)
        task_opts = dict(opts.pop("task"))
        kind = task_opts.pop("kind")
        tasks = {"path": WeightedPath, "coloring": Coloring}
        if kind not in tasks:
            raise ValueError(f"Unknown graph task: {kind}")
        cfg = cls(task=tasks[kind](**task_opts), model=ModelConfig(**opts.pop("model", {})), **opts)
        cfg.validate()
        return cfg


def read_config(path):
    return Config.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
```

#### `PLAN-012/graph_tasks/configs/path.yaml`

```yaml
task:
  kind: path
  edge_max: 3
  max_distance: 63
size: 4                 # grid side; 4x4 nodes
rounds: 8
model:
  width: 64
  heads: 4
  continuous_gradient: full
batch_size: 16
steps: 100
learning_rate: 0.001
seed: 17
eval_batches: 4
swap_probability: 0.5
```

#### `PLAN-012/graph_tasks/configs/coloring.yaml`

```yaml
task:
  kind: coloring
  colors: 3
  edge_probability: 0.25
  clue_fraction: 0.3
size: 10                # number of vertices
rounds: 5
model:
  width: 64
  heads: 4
  continuous_gradient: full
batch_size: 16
steps: 100
learning_rate: 0.001
seed: 17
eval_batches: 4
swap_probability: 0.5
```

#### `PLAN-012/graph_tasks/run.py`

```python
"""Train and evaluate graph-local loops; see README.md for command examples."""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from graph_tasks.coloring import Coloring
from graph_tasks.config import Config, read_config
from graph_tasks.evaluate import SPLIT_SEEDS, evaluate, generator, local_color_probe
from graph_tasks.intervention import Intervention
from graph_tasks.model import GraphLoop
from graph_tasks.paired import paired_probe

PRESETS = Path(__file__).resolve().with_name("configs")


def train(cfg, channel, regime, device):
    cfg.validate()
    if regime == "self_correction" and channel != "continuous" and cfg.swap_mode == "gaussian_noise":
        raise ValueError("Gaussian noise requires a continuous graph model.")
    if regime == "self_correction" and cfg.rounds < 2:
        raise ValueError("Self-correction training requires at least two rounds.")
    torch.manual_seed(cfg.seed)
    graph_rng = generator(device, cfg.seed)
    swap_rng = generator(device, cfg.seed + 1)
    model = GraphLoop(cfg.task, cfg.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    events = Counter()
    by_round = defaultdict(Counter)
    by_training_window = defaultdict(Counter)
    frequencies = torch.zeros(cfg.task.vocab, dtype=torch.long, device=device) if cfg.task.kind == "path" else None
    max_grad_norm = 0.0
    for step in range(cfg.steps):
        instance = cfg.task.sample(cfg.size, cfg.rounds, cfg.batch_size, graph_rng)
        if frequencies is not None:
            supervised = instance.trace[:, ~instance.graph.fixed]
            frequencies += torch.bincount(supervised.flatten(), minlength=cfg.task.vocab)
        event = (Intervention(cfg.task, instance, cfg.rounds, cfg.swap_probability, swap_rng, cfg.swap_after_round, cfg=cfg)
                 if regime == "self_correction" else None)
        optimizer.zero_grad(set_to_none=True)
        logits = model(instance.graph, cfg.rounds, channel, event)
        loss = cfg.task.loss(logits, instance)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step + 1}")
        loss.backward()
        norms = [torch.linalg.vector_norm(p.grad.detach()) for p in model.parameters() if p.grad is not None]
        grad_norm = torch.linalg.vector_norm(torch.stack(norms)).item()
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"Nonfinite gradient norm at step {step + 1}")
        max_grad_norm = max(max_grad_norm, grad_norm)
        optimizer.step()
        if event is not None:
            detail = dict(graphs=cfg.batch_size, available=event.available, requested=int(event.swap.requested.sum()),
                          applied=int(event.swap.applied.sum()), **event.errors)
            detail["remaining_rounds_sum"] = (cfg.rounds - event.after_round) * detail["applied"]
            events.update(detail)
            by_round[event.after_round].update(detail)
            by_training_window[step // 100 * 100 + 1].update(detail)
    runtime = {"torch_version": str(torch.__version__), "device": str(next(model.parameters()).device),
               "cpu_threads": torch.get_num_threads(),
               "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
    return model, {"steps": cfg.steps, "last_batch_loss": loss.item(), "last_loss": loss.item(), "last_grad_norm": grad_norm,
                   "avg_remaining_rounds": events["remaining_rounds_sum"]/events["applied"] if events["applied"] else None,
                   "max_grad_norm": max_grad_norm, "interventions": dict(events), "runtime": runtime,
                   "by_round": {k: dict(v) for k, v in by_round.items()},
                   "by_training_window": {k: dict(v) for k, v in by_training_window.items()},
                   "training_label_counts": frequencies.tolist() if frequencies is not None else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    cfg_choice = fit.add_mutually_exclusive_group(required=True)
    cfg_choice.add_argument("--task", choices=("path", "coloring"))
    cfg_choice.add_argument("--config", type=Path)
    fit.add_argument("--channel", choices=("discrete", "continuous"), default="continuous")
    fit.add_argument("--training", choices=("normal", "self_correction"), default="normal")
    fit.add_argument("--steps", type=int)
    fit.add_argument("--layers", type=int)
    fit.add_argument("--width", type=int)
    fit.add_argument("--seed", type=int)
    fit.add_argument("--output", type=Path, help="New directory for the checkpoint and ID metrics.")
    test = commands.add_parser("eval")
    test.add_argument("checkpoint", type=Path)
    test.add_argument("--split", choices=SPLIT_SEEDS, default="dev")
    test.add_argument("--batches", type=int)
    test.add_argument("--probe", choices=("clean", "swap", "local-color", "natural-color", "paired-swap"), default="clean")
    test.add_argument("--compare", type=Path, help="Second checkpoint evaluated on common events.")
    test.add_argument("--min-frequency", type=int, default=1)
    test.add_argument("--edge-max", type=int, help="Sample path edges up to this trained embedding index.")
    test.add_argument("--edge-probability", type=float, help="Change graph-coloring test density.")
    test.add_argument("--clue-fraction", type=float, help="Change the fraction of fixed coloring clues at evaluation.")
    for p in (fit, test):
        p.add_argument("--swap-mode", choices=("semantic_swap", "same_readout_swap", "gaussian_noise"))
        p.add_argument("--swap-probability", type=float)
        p.add_argument("--noise-scale", type=float)
        p.add_argument("--error-mode", choices=("any", "below_optimal", "underestimate", "overestimate"))
        p.add_argument("--require-clean-donor", action="store_true", default=None)
        p.add_argument("--cross-slot-pool", action="store_true", default=None)
        p.add_argument("--after-round", type=int)
        p.add_argument("--size", type=int, help="Grid side (path) or vertex count (coloring).")
        p.add_argument("--rounds", type=int)
        p.add_argument("--batch-size", type=int)
        p.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.command == "train":
        cfg = read_config(args.config or PRESETS / (args.task + ".yaml"))
        overrides = {k: getattr(args, k) for k in ("size", "rounds", "batch_size", "steps", "seed", "swap_mode",
                                                    "swap_probability", "noise_scale", "error_mode", "require_clean_donor", "cross_slot_pool")
                     if getattr(args, k) is not None}
        if args.after_round is not None:
            overrides["swap_after_round"] = args.after_round
        overrides["model"] = replace(cfg.model, **{k: getattr(args, k) for k in ("width", "layers") if getattr(args, k) is not None})
        cfg = replace(cfg, **overrides)
        if args.output is not None and args.output.exists():
            parser.error(f"Output directory already exists: {args.output}")
        model, training = train(cfg, args.channel, args.training, args.device)
        evaluation = evaluate(model, cfg, args.channel, cfg.size, cfg.rounds, cfg.eval_batches, "id", args.device,
                              label_counts=training["training_label_counts"])
        report = {"task": cfg.task.kind, "channel": args.channel, "training": args.training,
                  "train": training, "evaluation": evaluation}
        if args.output is not None:
            args.output.mkdir(parents=True)
            torch.save({"config": cfg.as_dict(), "channel": args.channel, "training": args.training,
                        "model": model.state_dict(), "training_label_counts": training["training_label_counts"]},
                       args.output / "model.pt")
            (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    else:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        cfg = Config.from_dict(state["config"])
        original_task = cfg.task
        train_bound = original_task.distance_bound(cfg.size) if original_task.kind == "path" else None
        # Evaluation defines its own intervention, even for older or control-trained checkpoints.
        cfg = replace(cfg, swap_mode=args.swap_mode or Config.swap_mode,
                      swap_probability=Config.swap_probability if args.swap_probability is None else args.swap_probability,
                      noise_scale=Config.noise_scale if args.noise_scale is None else args.noise_scale,
                      error_mode=args.error_mode or Config.error_mode, require_clean_donor=bool(args.require_clean_donor),
                      cross_slot_pool=bool(args.cross_slot_pool), swap_after_round=args.after_round)
        cfg.validate_intervention()
        if args.probe != "swap" and any(x is not None for x in (args.swap_mode, args.swap_probability, args.noise_scale)):
            parser.error("--swap-mode, --swap-probability and --noise-scale apply only to --probe swap.")
        if args.noise_scale is not None and cfg.swap_mode != "gaussian_noise":
            parser.error("--noise-scale requires --swap-mode gaussian_noise.")
        if args.probe not in ("swap", "paired-swap") and (
            cfg.error_mode != "any" or cfg.cross_slot_pool or cfg.require_clean_donor
        ):
            parser.error("Candidate filters apply only to --probe swap or paired-swap.")
        if args.after_round is not None and args.probe not in ("swap", "paired-swap", "natural-color"):
            parser.error("--after-round requires a cross-round intervention.")
        if args.edge_max is not None:
            if original_task.kind != "path" or not 1 <= args.edge_max <= original_task.edge_max:
                parser.error("--edge-max must use positive trained path edge indices.")
            cfg = replace(cfg, task=replace(cfg.task, edge_max=args.edge_max))
        if args.batch_size is not None:
            if args.batch_size < 1:
                parser.error("--batch-size must be positive.")
            cfg = replace(cfg, batch_size=args.batch_size)
        coloring_overrides = {k: getattr(args, k) for k in ("edge_probability", "clue_fraction")
                              if getattr(args, k) is not None}
        if coloring_overrides:
            if not isinstance(cfg.task, Coloring):
                parser.error("--edge-probability and --clue-fraction apply only to coloring.")
            cfg = replace(cfg, task=replace(cfg.task, **coloring_overrides))
        size = cfg.size if args.size is None else args.size
        rounds = cfg.rounds if args.rounds is None else args.rounds
        batches = cfg.eval_batches if args.batches is None else args.batches
        cfg.task.validate(size)
        model = GraphLoop(original_task, cfg.model).to(args.device)
        model.load_state_dict(state["model"])
        inputs = (model, cfg, state["channel"], size, rounds, batches, args.split, args.device)
        if args.compare and args.probe not in ("natural-color", "paired-swap"):
            parser.error("--compare requires natural-color or paired-swap")
        if args.probe in ("natural-color", "paired-swap"):
            models = {"primary": (model, state["channel"])}
            if args.compare:
                other = torch.load(args.compare, map_location=args.device, weights_only=True)
                other_cfg = Config.from_dict(other["config"])
                if other_cfg.task != original_task:
                    parser.error("Compare checkpoints with the same training task configuration.")
                other_model = GraphLoop(other_cfg.task, other_cfg.model).to(args.device)
                other_model.load_state_dict(other["model"])
                models["comparison"] = (other_model, other["channel"])
            evaluation = paired_probe(models, cfg, size, rounds, batches, args.split, args.device,
                                      natural_color=args.probe == "natural-color", boundary=cfg.swap_after_round)
            evaluation["primary_checkpoint"] = str(args.checkpoint)
            if args.compare:
                evaluation["comparison_checkpoint"] = str(args.compare)
                evaluation["comparison_training"] = other["training"]
        elif args.probe == "local-color":
            evaluation = local_color_probe(*inputs)
        else:
            evaluation = evaluate(*inputs, swapped=args.probe == "swap", label_counts=state.get("training_label_counts"),
                                  min_frequency=args.min_frequency, training_bound=train_bound)
        report = {"task": cfg.task.kind, "channel": state["channel"], "training": state["training"],
                  "evaluation": evaluation}
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
```

#### `PLAN-012/graph_tasks/evaluate.py`

```python
from collections import Counter, defaultdict
from dataclasses import asdict

import torch

from .coloring import Coloring
from .common import ratio
from .intervention import Intervention


# Held-out procedural streams independent of initialization and training seeds.
SPLIT_SEEDS = {"id": 21000011, "dev": 31000019, "test": 41000029}


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def completion_summary(first_rounds, budget):
    """Round numbers start at one. Zero internally means unobserved within budget."""
    first_counts = Counter(first for first, _ in first_rounds)
    total = len(first_rounds)
    observed_after = total - first_counts[0] - first_counts[budget]
    lost = sum(lost_round > 0 for _, lost_round in first_rounds)
    return {
        "graphs": total,
        "first_solved_counts": [first_counts[t] for t in range(1, budget + 1)],
        "never_solved": first_counts[0], "never_solved_rate": ratio(first_counts[0], total),
        "observed_after_first_solve": observed_after, "lost_after_solving": lost,
        "loss_rate_after_solving": ratio(lost, observed_after),
        "by_graph": [{"first_solved_round": first or None, "first_lost_round": lost_round or None}
                     for first, lost_round in first_rounds],
    }


def add_path_strata(counts, correct, free, in_bound, frequent):
    counts["graphs"] += len(free)
    solved = (correct | ~free).all(-1)
    counts["solved_graphs"] += int(solved.sum())
    for name, inside in (("id_bound", in_bound), ("frequent", frequent)):
        if inside is None:
            continue
        graph_inside = (inside | ~free).all(-1)
        for label, nodes, graphs in (("in", inside & free, graph_inside),
                                     ("out", ~inside & free, ~graph_inside)):
            prefix = f"{label}_{name}_"
            counts[prefix+"nodes"] += int(nodes.sum())
            counts[prefix+"correct"] += int((correct & nodes).sum())
            counts[prefix+"graphs"] += int(graphs.sum())
            counts[prefix+"solved"] += int((solved & graphs).sum())


def add_regional_errors(records, graph, target_mask, clean, dirty, trace, boundary):
    neighbors = (graph.gather(target_mask) & graph.weights.ne(0)).any(-1)
    cohort = target_mask.any(-1, keepdim=True) & ~graph.fixed
    for name, region in (("target", target_mask), ("one_hop", neighbors & ~target_mask),
                         ("other", ~neighbors & ~target_mask)):
        mask = cohort & region
        for t in range(boundary, len(trace)):
            c = clean[t] == trace[t]
            d = dirty[t] == trace[t]
            records[t-boundary+1, name].update(nodes=int(mask.sum()), clean_wrong=int((mask & ~c).sum()),
                                               dirty_wrong=int((mask & ~d).sum()), new_errors=int((mask & c & ~d).sum()),
                                               errors_removed=int((mask & ~c & d).sum()))


@torch.no_grad()
def evaluate(model, cfg, channel, size, rounds, batches, split, device, swapped=False, *,
             label_counts=None, min_frequency=1, training_bound=None):
    cfg.validate_intervention()
    if swapped and cfg.swap_mode == "gaussian_noise" and channel != "continuous":
        raise ValueError("Gaussian noise requires a continuous graph model.")
    if rounds < 1 or batches < 1 or (swapped and rounds < 2):
        raise ValueError("Invalid evaluation budget; swaps need at least two rounds.")
    task = cfg.task
    task.validate(size)
    data = generator(device, SPLIT_SEEDS[split])
    noise = generator(device, SPLIT_SEEDS[split] + 1)
    model.eval()
    names = ("clean", "swapped") if swapped else ("clean",)
    records = {name: [Counter() for _ in range(rounds)] for name in names}
    regional = defaultdict(Counter)
    by_boundary = defaultdict(Counter)
    frequencies = None if label_counts is None else torch.as_tensor(label_counts, device=device)
    if min_frequency < 1:
        raise ValueError("min_frequency must be positive")
    instance_is_path = not isinstance(task, Coloring)
    if instance_is_path:
        training_bound = task.distance_bound(cfg.size) if training_bound is None else training_bound
    first_rounds = {name: [] for name in names}
    events = Counter()
    for _ in range(batches):
        instance = task.sample(size, rounds, cfg.batch_size, data)
        graph = instance.graph
        for name in names:
            event = (Intervention(task, instance, rounds, cfg.swap_probability, noise, cfg.swap_after_round, cfg=cfg)
                     if name == "swapped" else None)
            logits = model(graph, rounds, channel, event)
            ids = graph.decode(logits)
            if name == "clean" and swapped:
                clean_ids = ids
            prev = graph.initial
            seen_error = torch.zeros(prev.size(0), dtype=torch.bool, device=device)
            first_solved = prev.new_zeros(prev.size(0))
            first_lost = torch.zeros_like(first_solved)
            if instance.trace is not None:
                in_bound = instance.solution <= training_bound
                above_id_bound = (~graph.fixed) & ~in_bound
                frequent = None if frequencies is None else frequencies[instance.solution] >= min_frequency
            for t in range(rounds):
                if instance.trace is not None:
                    counts = task.round_counts(instance, t, ids[t], prev)
                    solved = ids[t].eq(instance.solution).all(-1)
                    add_path_strata(records[name][t], ids[t].eq(instance.solution), ~graph.fixed, in_bound, frequent)
                    off_trace = (ids[t] != instance.trace[t]).any(-1)
                    records[name][t].update(first_readout_error_graphs=(off_trace & ~seen_error).sum().item(),
                                            graphs_seen=off_trace.numel(),
                                            final_distance_above_id_bound=above_id_bound.sum().item(),
                                            correct_above_id_bound=(ids[t].eq(instance.solution) & above_id_bound).sum().item())
                    seen_error |= off_trace
                else:
                    conflicts = task.conflicts(graph, ids[t])
                    counts = task.round_counts(instance, t, ids[t], prev, node_conflicts=conflicts)
                    solved = conflicts.eq(0).all(-1)
                records[name][t].update(counts)
                first_lost.masked_fill_((first_solved > 0) & ~solved & (first_lost == 0), t + 1)
                first_solved.masked_fill_(solved & (first_solved == 0), t + 1)
                prev = ids[t]
                if event is not None and t + 1 == event.after_round:
                    prev = event.handover_ids
            first_rounds[name].extend(torch.stack((first_solved, first_lost), dim=1).tolist())
            if event is not None:
                swap = event.swap
                applied = swap.applied
                detail = dict(graphs=len(applied), available=event.available, requested=int(swap.requested.sum()),
                              applied=int(applied.sum()), **event.errors)
                events.update(detail)
                by_boundary[event.after_round].update(detail)
                if instance_is_path:
                    add_regional_errors(regional, graph, applied, clean_ids, ids, instance.trace, event.after_round)
                for label, t in (("next", event.after_round), ("last", rounds - 1)):
                    if isinstance(task, Coloring):
                        okay = task.conflicts(graph, ids[t]) == 0
                    else:
                        okay = ids[t] == instance.trace[t]
                    events[label + "_correct_at_applied"] += (okay & applied).sum().item()
    report = {"size": size, "rounds": rounds, "split": split, "data_seed": SPLIT_SEEDS[split],
              "batches": batches, "batch_size": cfg.batch_size, "task_parameters": asdict(task),
              "probe": "clean", "perturbation": {"mode": "none"}}
    if not isinstance(task, Coloring):
        report["training_grid_side"] = cfg.size
        report["training_distance_bound"] = training_bound
        report["training_label_counts"] = label_counts
        report["min_training_frequency"] = min_frequency
    for name in names:
        report[name] = [{"round": t, **counts, **task.scores(counts)}
                        for t, counts in enumerate(records[name], 1)]
        if instance_is_path:
            for row in report[name]:
                row["graph_solved_rate"] = ratio(row["solved_graphs"], row["graphs"])
                for label in ("in_id_bound_", "out_id_bound_", "in_frequent_", "out_frequent_"):
                    if label+"graphs" in row:
                        row[label+"graph_solved_rate"] = ratio(row[label+"solved"], row[label+"graphs"])
                        row[label+"node_accuracy"] = ratio(row[label+"correct"], row[label+"nodes"])
    report["completion"] = {name: completion_summary(first_rounds[name], rounds) for name in names}
    if swapped:
        report["probe"] = "swap"
        report["perturbation"] = dict(mode=cfg.swap_mode, error_mode=cfg.error_mode,
                                      swap_probability=cfg.swap_probability, after_round=cfg.swap_after_round or "random",
                                      cross_slot_pool=cfg.cross_slot_pool, require_clean_donor=cfg.require_clean_donor,
                                      noise_scale=cfg.noise_scale if cfg.swap_mode == "gaussian_noise" else None,
                                      seed=SPLIT_SEEDS[split]+1, arms=list(names))
        report["interventions"] = dict(events)
        report["by_boundary"] = {k: dict(v) for k, v in by_boundary.items()}
        report["regional_errors"] = [dict(rounds_after=k, region=name, **v)
                                     for (k, name), v in sorted(regional.items())]
    return report


@torch.no_grad()
def local_color_probe(model, cfg, channel, size, rounds, batches, split, device):
    """Restart from a legal symbolic coloring and paired single-vertex alternatives."""
    cfg.validate_intervention()
    task = cfg.task
    if not isinstance(task, Coloring) or min(rounds, batches) < 1:
        raise ValueError("local-color requires the coloring task and positive budgets.")
    data = generator(device, SPLIT_SEEDS[split])
    rng = generator(device, SPLIT_SEEDS[split] + 2)
    model.eval()
    records = {arm: [Counter() for _ in range(rounds)] for arm in ("intact", "conflict", "legal_change")}
    total = 0
    for _ in range(batches):
        instance = task.sample(size, rounds, cfg.batch_size, data)
        g, witness = instance.graph, instance.solution
        used = task.used_colors(g, witness)
        palette = torch.arange(task.colors, device=device)
        alternative = ~used & (palette != witness[..., None])
        damageable = ~g.fixed & used.any(-1)
        comparable = damageable & alternative.any(-1)
        paired = comparable.any(-1)
        eligible = torch.where(paired[:, None], comparable, damageable)
        total += witness.size(0)
        b = torch.arange(witness.size(0), device=device)
        slots = torch.rand(witness.shape, generator=rng, device=device).masked_fill(~eligible, -1).argmax(-1)
        for arm in records:
            keep = paired if arm == "legal_change" else damageable.any(-1)
            start = witness.clone()
            if arm != "intact":
                choices = (used if arm == "conflict" else alternative)[b, slots]
                priority = torch.rand(choices.shape, generator=rng, device=device)
                replacement = priority.masked_fill(~choices, -1).argmax(-1)
                start[b[keep], slots[keep]] = replacement[keep]
            ids = g.decode(model(g, rounds, channel, start=start))
            for t, pred in enumerate(ids):
                conflicts = task.conflicts(g, pred)
                locally_valid = conflicts[b, slots].eq(0)
                retained = pred[b, slots].eq(start[b, slots])
                records[arm][t].update(
                    eligible_graphs=keep.sum().item(),
                    locally_valid=(locally_valid & keep).sum().item(),
                    globally_valid=(conflicts.eq(0).all(-1) & keep).sum().item(),
                    selected_color_retained=(retained & keep).sum().item(),
                    paired_graphs=paired.sum().item(), paired_locally_valid=(locally_valid & paired).sum().item(),
                    paired_color_retained=(retained & paired).sum().item(),
                    recolored_vertices=((pred != start) & keep[:, None]).sum().item())
    result = {"size": size, "rounds": rounds, "split": split, "data_seed": SPLIT_SEEDS[split],
              "batches": batches, "batch_size": cfg.batch_size, "task_parameters": asdict(task),
              "graphs_sampled": total, "probe": "local-color",
              "perturbation": dict(mode="symbolic_color_restart", after_round=0, arms=list(records),
                                   source="planted_coloring", seed=SPLIT_SEEDS[split]+2)}
    for arm, counts in records.items():
        result[arm] = [{"round": t, **c, "local_valid_rate": ratio(c["locally_valid"], c["eligible_graphs"])}
                       for t, c in enumerate(counts, 1)]
    return result
```

#### `PLAN-012/graph_tasks/paired.py`

```python
"""Natural graph trajectories. Paired models share graph, time, slot, old and injected symbols."""
from collections import Counter, defaultdict

import torch

from loop_grid.corruption import Swap
from .common import ratio
from .evaluate import generator, SPLIT_SEEDS
from .intervention import Planned


def donor_index(ids, fixed, slots, vocab, rng, *, any_slot, donor_valid):
    """One random matching donor per candidate symbol, without quadratic node-by-node comparisons."""
    b, n = ids.shape
    device = ids.device
    rows = torch.arange(b, device=device)
    if any_slot:
        source = torch.arange(b*n, device=device).expand(b, -1)
    else:
        source = rows[None, :] * n + slots[:, None]
    graph_ids = source // n
    usable = (graph_ids != rows[:, None]) & ~fixed.flatten()[source] & donor_valid.flatten()[source]
    values = ids.flatten()[source]
    # Shuffle once per recipient, then choose the first occurrence for each symbol.
    order = torch.rand(source.shape, generator=rng, device=device).argsort(-1)
    candidates = source.gather(1, order)
    symbols = values.gather(1, order)
    permitted = usable.gather(1, order)
    ranks = torch.arange(source.size(1), device=device).expand_as(source)
    first = torch.full((b, vocab), source.size(1), device=device, dtype=torch.long)
    first.scatter_reduce_(1, symbols, ranks.masked_fill(~permitted, source.size(1)), reduce="amin")
    available = first < source.size(1)
    return available, candidates.gather(1, first.clamp_max(source.size(1)-1))


@torch.no_grad()
def paired_probe(models, cfg, size, rounds, batches, split, device, *, natural_color=False, boundary=None):
    """Choose slots before seeing answers. An intact arm and all swap arms share each cohort."""
    cfg.validate_intervention()
    if cfg.batch_size < 2 or rounds < 2 or batches < 1:
        raise ValueError("A paired probe requires multiple graphs and at least two rounds.")
    if boundary is not None and not 1 <= boundary < rounds:
        raise ValueError("Probe boundary must leave a subsequent round.")
    task = cfg.task
    color = task.kind == "coloring"
    if natural_color and not color:
        raise ValueError("natural-color is a coloring probe")
    arm_names = ("conflict", "legal_change") if natural_color else ("error",)
    donor_filter = "correct_at_slot" if cfg.require_clean_donor else "free_slot"
    if natural_color:
        donor_filter = "solved_graph"
    data = generator(device, SPLIT_SEEDS[split])
    rng = generator(device, SPLIT_SEEDS[split]+3)
    counts, coverage = defaultdict(Counter), defaultdict(Counter)
    for model, _ in models.values():
        model.eval()
    for _ in range(batches):
        instance = task.sample(size, rounds, cfg.batch_size, data)
        g = instance.graph
        k = boundary or int(torch.randint(1, rounds, (), generator=rng, device=device))
        b, n = g.fixed.shape
        rows = torch.arange(b, device=device)
        slots = torch.rand(g.fixed.shape, generator=rng, device=device).masked_fill(g.fixed, -1).argmax(1)
        palette = torch.arange(task.vocab, device=device).expand(b, -1)
        trajectory, old, donors, choices, valid_donors = {}, {}, {}, {}, {}
        for name, (model, channel) in models.items():
            trajectory[name] = g.decode(model(g, rounds, channel))
            ids = trajectory[name][k-1]
            old[name] = ids[rows, slots]
            if color:
                local_ok = task.conflicts(g, ids) == 0
            else:
                local_ok = ids == instance.trace[k-1]
            recipient_ok = local_ok[rows, slots]
            if natural_color:
                recipient_ok = local_ok.all(1)
                donor_ok = recipient_ok[:, None].expand_as(ids)
            else:
                donor_ok = local_ok if cfg.require_clean_donor else torch.ones_like(local_ok)
            valid_donors[name] = donor_ok
            available, donors[name] = donor_index(ids, g.fixed, slots, task.vocab, rng,
                                                  any_slot=natural_color or cfg.cross_slot_pool, donor_valid=donor_ok)
            possible = available & recipient_ok[:, None] & (palette != old[name][:, None])
            if color:
                used = task.used_colors(g, ids)[rows, slots]
                choices[name] = {arm_names[0]: possible & used}
                if natural_color:
                    choices[name]["legal_change"] = possible & ~used
            else:
                if cfg.error_mode == "below_optimal":
                    possible &= palette < instance.solution[rows, slots, None]
                elif cfg.error_mode == "underestimate":
                    possible &= palette < old[name][:, None]
                elif cfg.error_mode == "overestimate":
                    possible &= palette > old[name][:, None]
                choices[name] = {"error": possible}
        cohorts = [(name, [name]) for name in models]
        if len(models) > 1:
            cohorts.append(("common", list(models)))
        rank = {arm: torch.rand(palette.shape, generator=rng, device=device) for arm in arm_names}
        for cohort, members in cohorts:
            shared_old = torch.stack([old[m] == old[members[0]] for m in members]).all(0)
            masks = {arm: torch.stack([choices[m][arm] for m in members]).all(0) for arm in arm_names}
            shared_donors = None
            if cohort == "common":
                first = trajectory[members[0]][k-1]
                valid = torch.stack([valid_donors[m] & (trajectory[m][k-1] == first) for m in members]).all(0)
                available, shared_donors = donor_index(first, g.fixed, slots, task.vocab, rng,
                                                       any_slot=natural_color or cfg.cross_slot_pool, donor_valid=valid)
                masks = {arm: values & available for arm, values in masks.items()}
            eligible = shared_old & torch.stack([x.any(1) for x in masks.values()]).all(0)
            coverage[cohort].update(sampled=b, eligible=int(eligible.sum()))
            if not eligible.any():
                continue
            mask = torch.zeros_like(g.fixed)
            mask[rows, slots] = eligible
            neighbor = (g.gather(mask) & g.weights.ne(0)).any(-1)
            unrelated = ~mask & ~neighbor & ~g.fixed & eligible[:, None]
            for m in members:
                model, channel = models[m]
                clean = trajectory[m]
                for arm in ("intact", *arm_names):
                    target = old[m]
                    pred = clean
                    if arm != "intact":
                        target = rank[arm].masked_fill(~masks[arm], -1).argmax(1)
                        donor_map = shared_donors if shared_donors is not None else donors[m]
                        index = donor_map[rows, target]
                        donor_graph, donor_slot = torch.zeros_like(clean[0]), torch.zeros_like(clean[0])
                        donor_graph[rows, slots], donor_slot[rows, slots] = index // n, index % n
                        event = Planned(Swap(k, mask, mask, donor_graph, donor_slot))
                        pred = g.decode(model(g, rounds, channel, event))
                    for t in range(k, rounds):
                        valid = task.conflicts(g, pred[t]) == 0 if color else pred[t] == instance.trace[t]
                        solved = valid.all(1) if color else (pred[t] == instance.solution).all(1)
                        record = counts[cohort, m, arm, t-k+1]
                        record.update(graphs=int(eligible.sum()), solved=int((eligible & solved).sum()),
                                      target_valid=int((eligible & valid[rows, slots]).sum()),
                                      identity_retained=int((eligible & (pred[t,rows,slots] == target)).sum()),
                                      unrelated_nodes=int(unrelated.sum()),
                                      unrelated_changed_from_boundary=int(((pred[t] != clean[k-1]) & unrelated).sum()),
                                      unrelated_different_from_intact=int(((pred[t] != clean[t]) & unrelated).sum()))
    results = []
    for (cohort, name, arm, offset), row in sorted(counts.items()):
        results.append(dict(cohort=cohort, model=name, arm=arm, rounds_after=offset, **row,
                            graph_solved_rate=ratio(row["solved"], row["graphs"]),
                            target_valid_rate=ratio(row["target_valid"], row["graphs"]),
                            identity_retained_rate=ratio(row["identity_retained"], row["graphs"]),
                            unrelated_changed_rate=ratio(row["unrelated_different_from_intact"], row["unrelated_nodes"])))
    return dict(split=split, size=size, rounds=rounds, after_round=boundary or "random", batch_size=cfg.batch_size,
                probe="natural-color" if natural_color else "paired-swap",
                perturbation=dict(mode="natural_color_swap" if natural_color else "semantic_swap",
                                  arms=["intact", *arm_names], after_round=boundary or "random", apply_to="all_eligible",
                                  error_mode=cfg.error_mode, cross_slot_pool=natural_color or cfg.cross_slot_pool,
                                  donor_filter=donor_filter,
                                  seed=SPLIT_SEEDS[split]+3),
                coverage={k: dict(**v, rate=ratio(v["eligible"], v["sampled"])) for k,v in coverage.items()}, results=results)
```

<a id="sequence-source"></a>

### Beyond / World

#### `PLAN-012/beyond_tasks/__init__.py`

```python
"""Clean sequential composition tasks from Beyond the Training Horizon."""

from . import fsc, kg, polynomial

PRESETS = {name: (task.build, args) for task in (polynomial, fsc, kg) for name, args in task.PRESETS.items()}


def make_world(preset, seed):
    build, args = PRESETS[preset]
    return build(*args, seed=seed)
```

#### `PLAN-012/beyond_tasks/tasks.py`

```python
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class Batch:
    tokens: Tensor   # real inputs, then right padding; no intermediate answers appended
    lengths: Tensor  # n = 1 + number of operations
    trace: Tensor    # s_0 ... s_H, then -1

    @property
    def answers(self):
        return self.trace.gather(1, (self.lengths - 1).unsqueeze(1)).squeeze(1)


@dataclass
class World:
    transitions: Tensor  # [state, operator] -> next state
    allowed: Tensor      # [state, edge index] -> valid operator
    operator_offset: int

    @property
    def symbols(self):
        return max(self.transitions.size(0), self.operator_offset + self.transitions.size(1))

    def sample(self, lengths, rng):
        if lengths.ndim != 1 or lengths.numel() == 0 or lengths.min().item() < 2:
            raise ValueError("Use a nonempty vector of real input lengths n >= 2.")
        b, n = len(lengths), int(lengths.max())
        current = torch.randint(self.transitions.size(0), (b,), generator=rng)
        tokens = torch.full((b, n), self.symbols, dtype=torch.long)
        trace = torch.full_like(tokens, -1)
        tokens[:, 0] = trace[:, 0] = current
        for position in range(1, n):
            edge = torch.randint(self.allowed.size(1), (b,), generator=rng)
            operator = self.allowed[current, edge]
            current = self.transitions[current, operator]
            real = position < lengths
            tokens[real, position] = operator[real] + self.operator_offset
            trace[real, position] = current[real]
        return Batch(tokens, lengths, trace)
```

#### `PLAN-012/beyond_tasks/polynomial/__init__.py`

```python
"""Polynomial iteration with nonzero multipliers and a shared integer alphabet."""
import torch

from ..tasks import World

PRESETS = {f"poly-{m}": (m,) for m in (11, 19, 25, 29, 30, 35, 40, 50)}


def build(modulus, *, seed):
    multipliers = torch.arange(1, modulus)
    transitions = (torch.arange(modulus)[:, None] * multipliers + 1) % modulus
    return World(transitions, torch.arange(modulus - 1).repeat(modulus, 1), operator_offset=1)
```

#### `PLAN-012/beyond_tasks/fsc/__init__.py`

```python
"""Finite-state composition with a fixed library of random maps."""
import torch

from ..tasks import World

PRESETS = {f"fsc-s{s}-f{f}-a{a}": (s, f, a / 100)
           for s in (16, 32) for f in (8, 16) for a in (50, 100)}


def build(states, functions, fraction_bijective, *, seed):
    rng = torch.Generator().manual_seed(seed)
    maps = torch.stack([torch.randperm(states, generator=rng) for _ in range(functions)], dim=1)
    for i in torch.randperm(functions, generator=rng)[int(functions * fraction_bijective):]:
        column = torch.randint(states, (states,), generator=rng)
        while column.unique().numel() == states:
            column = torch.randint(states, (states,), generator=rng)
        maps[:, i] = column
    return World(maps, torch.arange(functions).repeat(states, 1), operator_offset=states)
```

#### `PLAN-012/beyond_tasks/kg/__init__.py`

```python
"""Knowledge-graph walks: permutation relations with a restricted outgoing set."""
import torch

from ..tasks import World

PRESETS = {f"kg-r{r}-d{d}": (100, r, d)
           for r, d in ((10, 5), (10, 10), (20, 5), (20, 10), (8, 8), (12, 12))}


def build(entities, relations, degree, *, seed):
    rng = torch.Generator().manual_seed(seed)
    maps = torch.stack([torch.randperm(entities, generator=rng) for _ in range(relations)], dim=1)
    allowed = torch.stack([torch.randperm(relations, generator=rng)[:degree] for _ in range(entities)])
    return World(maps, allowed, operator_offset=entities)
```

<a id="mr-source"></a>

### Beyond / Transformer

#### `PLAN-012/beyond_tasks/model.py`

```python
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    mode: str = "mr"
    width: int = 256
    heads: int = 2
    layers: int = 3

    def __post_init__(self):
        if self.mode not in ("mr", "dr"):
            raise ValueError("mode must be mr or dr")
        if min(self.width, self.heads, self.layers) < 1 or self.width % self.heads:
            raise ValueError("Use positive dimensions and a width divisible by the number of heads.")


class CausalBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.width
        self.heads = cfg.heads
        self.attn_norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp_norm = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))

    def forward(self, x, allowed):
        b, n, d = x.shape
        q, k, v = self.qkv(self.attn_norm(x)).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        update = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, is_causal=allowed is None)
        x = x + self.proj(update.transpose(1, 2).reshape(b, n, d))
        return x + self.mlp(self.mlp_norm(x))


class BeyondLoop(nn.Module):
    """Shared causal GPT-2 stack; output logits cover the entire mode-specific vocabulary."""

    def __init__(self, symbols, cfg):
        super().__init__()
        self.mode = cfg.mode
        self.pad = symbols
        self.eq = symbols + 1 if self.mode == "mr" else None
        vocab = symbols + (2 if self.mode == "mr" else 1)
        self.embedding = nn.Embedding(vocab, cfg.width)
        self.blocks = nn.ModuleList(CausalBlock(cfg) for _ in range(cfg.layers))
        self.final_norm = nn.LayerNorm(cfg.width)
        self.readout = nn.Linear(cfg.width, vocab, bias=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)
        for block in self.blocks:
            for projection in (block.proj, block.mlp[-1]):
                nn.init.normal_(projection.weight, std=0.02 / math.sqrt(2 * cfg.layers))
        if self.mode == "dr":
            self.readout.weight = self.embedding.weight

    def forward(self, tokens, lengths, rounds=None, *, intervention=None, return_states=False):
        if rounds is not None and rounds < 1:
            raise ValueError("rounds must be positive")
        if intervention is not None and self.mode != "mr":
            raise ValueError("State substitution is implemented for MR only.")
        rows = torch.arange(tokens.size(0), device=tokens.device)
        sequence = F.pad(tokens, (0, 1), value=self.pad)
        allowed = None
        if self.mode == "mr":
            sequence[rows, lengths] = self.eq
            embedded = self.embedding(sequence)
            state = torch.zeros_like(embedded)
            passes = int(lengths.max()) if rounds is None else rounds
        else:
            if rounds is None:
                raise ValueError("DR requires an explicit recurrence budget.")
            pos = torch.arange(sequence.size(1), device=tokens.device)
            causal = pos[:, None] >= pos[None, :]
            allowed = causal & (pos < lengths[:, None])[:, None, None, :]
            state = self.embedding(sequence)
            passes = rounds

        snapshots = []
        active_rounds = lengths if rounds is None else torch.full_like(lengths, rounds)
        for t in range(passes):
            update = state + embedded if self.mode == "mr" else state
            for block in self.blocks:
                update = block(update, allowed)
            if self.mode == "mr":
                update = self.final_norm(update)
                # In a mixed-length training batch each example stops after its own n passes.
                if rounds is None:
                    update = torch.where((lengths > t)[:, None, None], update, state)
            state = update
            if return_states:
                snapshots.append(state)  # natural write, before the optional exchange
            if intervention is not None and t + 1 == intervention.after_round:
                state = intervention.apply(state, active_rounds, self.readout)
        answer = state[rows, lengths] if self.mode == "mr" else self.final_norm(state[:, -1])
        logits = self.readout(answer)
        return (logits, torch.stack(snapshots)) if return_states else logits
```

#### `PLAN-012/beyond_tasks/intervention.py`

```python
"""Whole-slot MR exchanges. Oracle trajectories select events, never enter model inputs."""
from collections import Counter

import torch


def continuations(world, batch, step, recipients, donors):
    """Run each recipient suffix on its donor prefix. Keep invalid KG paths separate."""
    state = batch.trace[donors, step].clone()
    legal = torch.ones_like(state, dtype=torch.bool)
    for pos in range(step + 1, batch.tokens.size(1)):
        active = pos < batch.lengths[recipients]
        op = (batch.tokens[recipients, pos] - world.operator_offset).clamp(0, world.transitions.size(1) - 1)
        legal &= ~active | (world.allowed[state] == op[:, None]).any(-1)
        state = torch.where(active, world.transitions[state, op], state)
    return state, legal


def candidate_pairs(world, batch, step, *, three=False, same_state=False):
    """Return recipient-by-donor eligibility and pair-level oracle denominators (CPU)."""
    b = len(batch.lengths)
    mask = torch.zeros((b, b), dtype=torch.bool)
    counts = Counter()
    if step >= batch.trace.size(1):
        return mask, counts
    same_length = batch.lengths[:, None] == batch.lengths
    has_suffix = batch.lengths > step + 1
    different_state = batch.trace[:, step, None] != batch.trace[:, step]
    pool = same_length & has_suffix[:, None] & ~torch.eye(b, dtype=torch.bool)
    pool &= ~different_state if same_state else different_state
    r, d = pool.nonzero(as_tuple=True)
    if r.numel():
        cf, legal = continuations(world, batch, step, r, d)
        a, other = batch.answers[r], batch.answers[d]
        counts.update(candidate_pairs=len(r), illegal_suffix_pairs=int((~legal).sum()),
                      coalesced_pairs=int((legal & (cf == a)).sum()))
        keep = legal if same_state else legal & (cf != a)
        if three:
            keep &= (cf != other) & (a != other)
        mask[r, d] = keep
    return mask, counts


class MRExchange:
    """One boundary per batch. All donors are read before any recipient is overwritten."""
    def __init__(self, batch, step, site, after_round, candidates, probability, rng, *,
                 mode="semantic_swap", require_decoded=False, noise_scale=1.0, position=None):
        if step < 1 or after_round < 1 or not 0 <= probability <= 1 or noise_scale < 0:
            raise ValueError("Invalid exchange boundary, reference step, probability or noise scale.")
        if site not in ("eq", "prefix_pos", "prefix_slice"):
            raise ValueError("Unknown intervention site")
        if position is not None and (position < 0 or site == "eq"):
            raise ValueError("Explicit nonnegative positions apply to prefix interventions.")
        if mode not in ("semantic_swap", "same_state_swap", "gaussian_noise"):
            raise ValueError("Unknown intervention mode")
        self.batch, self.step, self.site = batch, step, site
        self.position = step if position is None else position
        self.after_round, self.candidates = after_round, candidates
        self.probability, self.rng = probability, rng
        self.mode, self.require_decoded, self.noise_scale = mode, require_decoded, noise_scale
        self.counts = Counter(examples=len(batch.lengths), active=0, requested=0, available=0,
                              applied=0, applied_slots=0, remaining_rounds_sum=0)
        self.rows = torch.empty(0, dtype=torch.long)
        self.donors = self.rows

    def apply(self, state, active_rounds, readout):
        lengths = self.batch.lengths
        # The boundary is one-based; both participants must have a subsequent pass.
        live = (active_rounds.detach().cpu() > self.after_round) & (lengths > self.step + 1)
        pos = lengths if self.site == "eq" else torch.full_like(lengths, self.position)
        if self.site != "eq":
            live &= pos < lengths
        pool = self.candidates & live[:, None] & live[None, :]
        if self.require_decoded and live.any():
            with torch.no_grad():
                where = pos.clamp_max(state.size(1) - 1).to(state.device)
                ids = readout(state[torch.arange(len(pos), device=state.device), where]).argmax(-1).cpu()
                good = ids == self.batch.trace[:, self.step]
            pool &= good[:, None] & good[None, :]
        available = pool.any(1)
        requested = live & (torch.rand(len(live), generator=self.rng) < self.probability)
        self.rows = (requested & available).nonzero().flatten()
        ranks = torch.rand(pool.shape, generator=self.rng)
        self.donors = ranks.masked_fill(~pool, -1).argmax(1)[self.rows]
        selected = len(self.rows)
        self.counts.update(active=int(live.sum()), requested=int(requested.sum()), available=int(available.sum()),
                           applied=selected, applied_slots=selected * (self.position + 1 if self.site == "prefix_slice" else 1),
                           remaining_rounds_sum=int((active_rounds.cpu()[self.rows] - self.after_round).sum()))
        if not selected:
            return state
        rows, donors = self.rows.to(state.device), self.donors.to(state.device)
        if self.site == "prefix_slice":
            positions = torch.arange(self.position + 1, device=state.device)[None, :]
            rows, donors = rows[:, None], donors[:, None]
        else:
            positions = pos[self.rows].to(state.device)
        if self.mode == "gaussian_noise":
            original = state[rows, positions]
            noise = torch.randn(original.shape, generator=self.rng, dtype=torch.float32).to(original)
            scale = original.detach().norm(dim=-1, keepdim=True) / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            replacement = original + self.noise_scale * noise * scale
        else:
            replacement = state[donors, positions].detach()
        written = state.clone()
        written[rows, positions] = replacement
        return written
```

#### `PLAN-012/beyond_tasks/probe.py`

```python
"""Separate deliberately constructed three-endpoint trials from in-batch donor availability."""
from collections import Counter, defaultdict

import torch

from .tasks import Batch
from .intervention import MRExchange, candidate_pairs, continuations


def three_endpoint_batch(world, length, step, count, rng):
    """Rejection-sample independent pairs; never retry indefinitely on sparse worlds."""
    tokens, traces, targets = [], [], []
    stats = Counter()
    for _ in range(32):
        remaining = count - len(targets)
        if not remaining:
            break
        draws = max(remaining, 16)
        q = world.sample(torch.full((2 * draws,), length), rng)
        r = torch.arange(draws)
        d = r + draws
        cf, legal = continuations(world, q, step, r, d)
        diff = q.trace[r, step] != q.trace[d, step]
        same_end = cf == q.answers[r]
        accepted = diff & legal & ~same_end & (q.answers[r] != q.answers[d]) & (cf != q.answers[d])
        stats.update(drawn=draws, different_prefix_states=int(diff.sum()),
                     illegal_after_different_prefix=int((diff & ~legal).sum()),
                     coalesced_after_different_prefix=int((diff & legal & same_end).sum()),
                     qualified=int(accepted.sum()))
        keep = accepted.nonzero().flatten()[:remaining]
        tokens.extend(torch.stack((q.tokens[keep], q.tokens[keep + draws]), 1).unbind())
        traces.extend(torch.stack((q.trace[keep], q.trace[keep + draws]), 1).unbind())
        targets.extend(cf[keep].tolist())
    stats["used"] = len(targets)
    if not targets:
        return None, None, stats
    return Batch(torch.cat(tokens), torch.full((2 * len(targets),), length), torch.cat(traces)), torch.tensor(targets), stats


def summarize_outcomes(counts):
    total = counts["events"]
    rate = lambda value: value / total if total else None
    names = ("recipient", "donor", "counterfactual", "other")
    return dict(events=total, **{name: counts[name] for name in names},
                rates={name: rate(counts[name]) for name in names},
                mean_probability_change={name: rate(counts[name + "_delta"]) for name in names[:3]})


def outcomes(clean, changed, labels, mask):
    old, new, goals = clean[mask], changed[mask], labels[mask]
    hit = new.argmax(1)[:, None] == goals
    delta = (new.softmax(-1) - old.softmax(-1)).gather(1, goals)
    stats = Counter(events=len(goals), other=int((~hit.any(1)).sum()))
    for i, name in enumerate(("recipient", "donor", "counterfactual")):
        stats[name] = int(hit[:, i].sum())
        stats[name + "_delta"] = float(delta[:, i].sum())
    return stats


@torch.no_grad()
def probe(model, world, args, trained_length, device, *, training_requires_decoded=True):
    if model.mode != "mr" or not 1 <= args.prefix_step < args.length - 1:
        raise ValueError("MR probe needs at least one operation on each side of the cut.")
    if args.batch_size < 2:
        raise ValueError("Donor-pool assessment requires batch size >= 2.")
    budget = args.rounds or args.length
    boundaries = sorted(set(args.after_round or [max(1, budget // 2)]))
    if any(k >= budget for k in boundaries):
        raise ValueError("Every exchange must precede the final pass.")
    cap = args.pool_cap or trained_length
    if cap < 2:
        raise ValueError("pool-cap must be >= 2")
    seed = 31000019 if args.split == "dev" else 41000029
    pair_rng = torch.Generator().manual_seed(seed + args.length)
    pool_rng = torch.Generator().manual_seed(seed + 1)
    exchange_rng = torch.Generator().manual_seed(seed + 2)
    sites = list(dict.fromkeys(args.sites))
    positions = list(dict.fromkeys(args.positions or [args.prefix_step]))
    if any(pos < 0 or pos >= args.length for pos in positions):
        raise ValueError("Each prefix position must identify a real input.")
    keys = [(boundary, site, pos) for boundary in boundaries for site in sites
            for pos in ([None] if site == "eq" else positions)]
    stats = {key: defaultdict(Counter) for key in keys}
    constructions, pair_stats = Counter(), Counter()
    model.eval()
    for _ in range(args.batches):
        lengths = torch.randint(2, cap + 1, (args.batch_size,), generator=pool_rng)
        q = world.sample(lengths, pool_rng)
        candidates, log = candidate_pairs(world, q, args.prefix_step)
        pair_stats.update(log)
        triple_candidates, _ = candidate_pairs(world, q, args.prefix_step, three=True)
        _, natural_states = model(q.tokens.to(device), lengths.to(device), return_states=True)
        for k, site, pos in keys:
            for label, pool, decoded_filter in (("pool", candidates, training_requires_decoded),
                                                ("triple_pool", triple_candidates, args.require_decoded)):
                event = MRExchange(q, args.prefix_step, site, k, pool, 1., exchange_rng,
                                   require_decoded=decoded_filter, position=pos)
                if k < len(natural_states):
                    event.apply(natural_states[k-1], lengths, model.readout)
                stats[k, site, pos][label].update(event.counts)
        q, cf, counts = three_endpoint_batch(world, args.length, args.prefix_step, args.batch_size, pair_rng)
        constructions.update(counts)
        if q is None:
            continue
        n = len(cf)
        r = torch.arange(0, 2 * n, 2)
        d = r + 1
        directed = torch.zeros(2 * n, 2 * n, dtype=torch.bool)
        directed[r, d] = True
        tokens, lens = q.tokens.to(device), q.lengths.to(device)
        clean, states = model(tokens, lens, budget, return_states=True)
        correct = clean.argmax(-1).cpu() == q.answers
        labels = torch.stack((q.answers[r], q.answers[d], cf), 1).to(device)
        for k, site, pos in keys:
            entry = stats[k, site, pos]
            address = args.length if site == "eq" else pos
            decoded = model.readout(states[k-1, :, address]).argmax(-1).cpu() == q.trace[:, args.prefix_step]
            entry["reads"].update(examples=2*n, correct=int(decoded.sum()))
            event = MRExchange(q, args.prefix_step, site, k, directed, 1., exchange_rng,
                               require_decoded=args.require_decoded, position=pos)
            changed = model(tokens, lens, budget, intervention=event)
            applied = torch.zeros(2*n, dtype=torch.bool)
            applied[event.rows] = True
            for label, mask in (("all_applied", applied[r]),
                                ("both_clean_correct", applied[r] & correct[r] & correct[d])):
                entry[label].update(outcomes(clean[r], changed[r], labels, mask.to(device)))
    result = []
    for (k, site, pos), entry in stats.items():
        pool = dict(entry["pool"])
        pool["available_per_example"] = pool.get("available", 0) / pool["examples"]
        triple_pool = dict(entry["triple_pool"])
        triple_pool["available_per_example"] = triple_pool["available"] / triple_pool["examples"]
        result.append(dict(after_round=k, site=site, position=args.length if pos is None else pos, natural_training_pool=pool,
                           natural_three_endpoint_pool=triple_pool,
                           intermediate_readout=dict(entry["reads"]),
                           **{s: summarize_outcomes(entry[s]) for s in ("all_applied", "both_clean_correct")}))
    perturbation = dict(mode="semantic_swap", sites=sites, prefix_positions=positions if sites != ["eq"] else [],
                        after_rounds=boundaries, prefix_step=args.prefix_step, require_decoded=args.require_decoded,
                        apply_to="all_eligible", pair_seed=seed+args.length, pool_seed=seed+1, exchange_seed=seed+2)
    return dict(split=args.split, length=args.length, budget=budget, prefix_step=args.prefix_step,
                probe="three-endpoint", perturbation=perturbation,
                pool_cap=cap, constructed_pairs=dict(constructions), natural_pool_pairs=dict(pair_stats),
                require_decoded=args.require_decoded, training_pool_requires_decoded=training_requires_decoded,
                results=result)
```

#### `PLAN-012/beyond_tasks/run.py`

```python
"""Train a loop, evaluate clean length generalization, or probe MR state exchange."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from beyond_tasks import PRESETS, make_world
from beyond_tasks.model import BeyondLoop, ModelConfig
from beyond_tasks.tasks import World
from beyond_tasks.intervention import MRExchange, candidate_pairs
from beyond_tasks.probe import probe


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


@torch.no_grad()
def score(model, world, length, budgets, batches, batch_size, rng, device, *, trajectory=False):
    """Every budget is evaluated on exactly the same queries."""
    model.eval()
    correct = [0] * len(budgets)
    paths = [Counter() for _ in budgets]
    lengths = torch.full((batch_size,), length, dtype=torch.long)
    device_lengths = lengths.to(device)
    for _ in range(batches):
        batch = world.sample(lengths, rng)
        tokens, answers = batch.tokens.to(device), batch.answers.to(device)
        for i, rounds in enumerate(budgets):
            if trajectory:
                logits, states = model(tokens, device_lengths, rounds, return_states=True)
                if model.mode == "mr":
                    writes = states[:, torch.arange(batch_size, device=device), device_lengths]
                else:
                    writes = model.final_norm(states[:, :, -1])
                matches = model.readout(writes).argmax(-1) == answers
                solved = torch.zeros_like(answers, dtype=torch.bool)
                lost = torch.zeros_like(solved)
                for k, now in enumerate(matches, 1):
                    paths[i]["correct", k] += int(now.sum())
                    paths[i]["first", k] += int((now & ~solved).sum())
                    lost |= solved & ~now
                    solved |= now
                paths[i]["lost"] += int(lost.sum())
                paths[i]["solved"] += int(solved.sum())
            else:
                logits = model(tokens, device_lengths, rounds)
            correct[i] += int((logits.argmax(-1) == answers).sum())
    total = batches * batch_size
    output = [{"length": length, "hops": length - 1, "rounds": length if r is None else r,
             "correct": hits, "examples": total, "accuracy": hits / total}
            for r, hits in zip(budgets, correct)]
    if trajectory:
        for row, path in zip(output, paths):
            t = row["rounds"]
            observed_after = path["solved"] - path["first", t]
            row["trajectory"] = [dict(round=k, correct=path["correct", k], accuracy=path["correct", k]/total,
                                      first_solved=path["first", k]) for k in range(1, t+1)]
            row.update(never_solved=total-path["solved"], observed_after_first_solve=observed_after,
                       lost_after_solving=path["lost"],
                       loss_rate_after_solving=path["lost"]/observed_after if observed_after else None)
    return output


def train(args):
    dirty = args.training == "self_correction"
    if dirty and (args.mode != "mr" or args.batch_size < 2):
        raise ValueError("Self-correction requires MR and batch size >= 2.")
    if not 0 <= args.swap_probability <= 1 or not math.isfinite(args.noise_scale) or args.noise_scale < 0:
        raise ValueError("Invalid intervention probability or noise scale.")
    if dirty and (args.prefix_step + 1 >= args.max_length or (args.after_round or 1) >= args.max_length):
        raise ValueError("The final training length leaves no eligible prefix, suffix or boundary.")
    if dirty and args.position is not None and not 0 <= args.position < args.max_length:
        raise ValueError("The selected prefix position is outside all training inputs.")
    if not 2 <= args.start_length <= args.max_length:
        raise ValueError("Require 2 <= start-length <= max-length")
    if not math.isfinite(args.lr) or args.lr <= 0 or not 0 < args.threshold <= 1:
        raise ValueError("Expected a positive learning rate and a threshold in (0, 1].")
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    torch.manual_seed(args.seed)
    data = torch.Generator().manual_seed(args.seed)
    schedule = torch.Generator().manual_seed(args.seed + 1)
    validation = torch.Generator().manual_seed(args.seed + 2)
    noise = torch.Generator().manual_seed(args.seed + 3)
    dose, pair_counts = Counter(), Counter()
    dose_by_round = defaultdict(Counter)
    dose_by_training_window = defaultdict(Counter)
    max_grad_norm = 0.
    world = make_world(args.task, args.world_seed)
    cfg = ModelConfig(args.mode, args.width, args.heads, args.layers)
    model = BeyondLoop(world.symbols, cfg).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    cap = args.start_length
    longest_seen = 0
    for step in range(1, args.steps + 1):
        model.train()
        lengths = torch.randint(2, cap + 1, (args.batch_size,), generator=data)
        longest_seen = max(longest_seen, int(lengths.max()))
        batch = world.sample(lengths, data)
        rounds = None
        if cfg.mode == "dr":
            rounds = int(torch.poisson(torch.tensor(4.0), generator=schedule).clamp(2, 8))
        optimizer.zero_grad(set_to_none=True)
        event = None
        if dirty:
            last = int(lengths.max()) - 1
            boundary = args.after_round
            if boundary is None:
                if args.timing == "random":
                    boundary = int(torch.randint(1, last + 1, (), generator=noise))
                else:
                    boundary = last if args.timing == "late" else (last + 1) // 2
            candidates, counts = candidate_pairs(world, batch, args.prefix_step,
                                                  same_state=args.swap_mode == "same_state_swap")
            pair_counts.update(counts)
            event = MRExchange(batch, args.prefix_step, args.site, boundary, candidates, args.swap_probability,
                               noise, mode=args.swap_mode, require_decoded=args.require_decoded,
                               noise_scale=args.noise_scale, position=args.position)
        logits = model(batch.tokens.to(args.device), lengths.to(args.device), rounds, intervention=event)
        if event is not None:
            dose.update(event.counts)
            dose_by_round[boundary].update(event.counts)
            dose_by_training_window[(step - 1) // 100 * 100 + 1].update(event.counts)
        loss = F.cross_entropy(logits, batch.answers.to(args.device))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        loss.backward()
        grads = [p.grad.detach().norm() for p in model.parameters() if p.grad is not None]
        grad_norm = float(torch.stack(grads).norm())
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"Nonfinite gradient at step {step}")
        max_grad_norm = max(max_grad_norm, grad_norm)
        optimizer.step()
        if cap < args.max_length and step < args.steps:
            if cfg.mode == "mr" and step % args.curriculum_every == 0:
                cap += 1
            elif cfg.mode == "dr" and step % args.check_every == 0:
                gate = score(model, world, cap, [8], args.check_batches, args.batch_size, validation, args.device)
                if gate[0]["accuracy"] >= args.threshold:
                    cap += 1

    settings = {k: v for k, v in vars(args).items() if k not in ("command", "output")}
    summary = dict(last_loss=loss.item(), curriculum_cap=cap, max_length_seen=longest_seen, steps=args.steps,
                   last_grad_norm=grad_norm, max_grad_norm=max_grad_norm, interventions=dict(dose),
                   avg_remaining_rounds=dose["remaining_rounds_sum"]/dose["applied"] if dose["applied"] else None,
                   by_round={k: dict(v) for k, v in dose_by_round.items()},
                   by_training_window={k: dict(v) for k, v in dose_by_training_window.items()},
                   candidate_pairs=dict(pair_counts))
    checkpoint = {"task": args.task, "world": asdict(world), "config": asdict(cfg),
                  "model": model.state_dict(), "settings": settings, "summary": summary}
    args.output.mkdir(parents=True, exist_ok=False)
    partial = args.output / "model.pt.partial"
    torch.save(checkpoint, partial)
    partial.replace(args.output / "model.pt")
    return {"checkpoint": str(args.output / "model.pt"), **summary}


def evaluate(args):
    if args.command == "eval" and min(args.lengths) < 2:
        raise ValueError("Real input length includes the initial state and at least one operation.")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = ModelConfig(**saved["config"])
    world = World(**saved["world"])
    model = BeyondLoop(world.symbols, cfg).to(args.device)
    model.load_state_dict(saved["model"])
    if args.command == "probe":
        return dict(task=saved["task"], **probe(model, world, args, saved["summary"]["max_length_seen"], args.device,
                    training_requires_decoded=saved["settings"].get("require_decoded", True)))
    budgets = args.rounds or ([None] if cfg.mode == "mr" else [8])
    results = []
    base_seed = {"dev": 31000019, "test": 41000029}[args.split]
    for length in args.lengths:
        rng = torch.Generator().manual_seed(base_seed + length)
        results.extend(score(model, world, length, budgets, args.batches, args.batch_size, rng, args.device,
                             trajectory=args.trajectory))
    return {"task": saved["task"], "model": cfg.mode, "world_seed": saved["settings"]["world_seed"],
            "train_max_length_seen": saved["summary"]["max_length_seen"], "split": args.split,
            "split_seed": base_seed, "batch_size": args.batch_size, "probe": "clean",
            "perturbation": {"mode": "none"}, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List all 22 paper presets")
    fit = commands.add_parser("train")
    fit.add_argument("--task", required=True, choices=PRESETS)
    fit.add_argument("--mode", choices=("mr", "dr"), default="mr")
    fit.add_argument("--training", choices=("normal", "self_correction"), default="normal")
    fit.add_argument("--swap-probability", type=float, default=.25)
    fit.add_argument("--site", choices=("eq", "prefix_pos", "prefix_slice"), default="prefix_pos")
    fit.add_argument("--prefix-step", type=positive, default=1)
    fit.add_argument("--position", type=int, help="Prefix token index, independently of the reference step.")
    fit.add_argument("--after-round", type=positive)
    fit.add_argument("--timing", choices=("random", "mid", "late"), default="random")
    fit.add_argument("--swap-mode", choices=("semantic_swap", "same_state_swap", "gaussian_noise"), default="semantic_swap")
    fit.add_argument("--noise-scale", type=float, default=1.)
    fit.add_argument("--require-decoded", action=argparse.BooleanOptionalAction, default=True,
                     help="Require both native readouts to match their reference prefix. Disable for oracle-only pairing.")
    fit.add_argument("--output", type=Path, required=True, help="New checkpoint directory")
    fit.add_argument("--width", type=positive, default=256)
    fit.add_argument("--heads", type=positive, default=2)
    fit.add_argument("--layers", type=positive, default=3)
    fit.add_argument("--steps", type=positive, default=12000)
    fit.add_argument("--lr", type=float, default=3e-4)
    fit.add_argument("--seed", type=int, default=17)
    fit.add_argument("--world-seed", type=int, default=42)
    fit.add_argument("--start-length", type=positive, default=3)
    fit.add_argument("--max-length", type=positive, default=12)
    fit.add_argument("--curriculum-every", type=positive, default=1000, help="MR steps per length increment")
    fit.add_argument("--check-every", type=positive, default=100, help="DR steps between curriculum checks")
    fit.add_argument("--check-batches", type=positive, default=4)
    fit.add_argument("--threshold", type=float, default=0.95)
    test = commands.add_parser("eval")
    test.add_argument("checkpoint", type=Path)
    test.add_argument("--lengths", nargs="+", type=positive, required=True)
    test.add_argument("--rounds", nargs="+", type=positive, help="Fixed budgets. Defaults: MR=n, DR=8.")
    test.add_argument("--batches", type=positive, default=8)
    test.add_argument("--trajectory", action="store_true", help="Record clean per-round endpoint accuracy and relapse.")
    test.add_argument("--split", choices=("dev", "test"), default="dev")
    diagnostic = commands.add_parser("probe", help="Three-endpoint exchange and natural donor availability")
    diagnostic.add_argument("checkpoint", type=Path)
    diagnostic.add_argument("--length", type=positive, required=True)
    diagnostic.add_argument("--prefix-step", type=positive, default=1)
    diagnostic.add_argument("--sites", nargs="+", choices=("eq", "prefix_pos", "prefix_slice"), default=["eq", "prefix_pos"])
    diagnostic.add_argument("--positions", type=int, nargs="+", help="Prefix token indices; defaults to prefix-step.")
    diagnostic.add_argument("--rounds", type=positive)
    diagnostic.add_argument("--after-round", type=positive, nargs="+")
    diagnostic.add_argument("--pool-cap", type=positive)
    diagnostic.add_argument("--require-decoded", action="store_true")
    diagnostic.add_argument("--split", choices=("dev", "test"), default="dev")
    diagnostic.add_argument("--batches", type=positive, default=8)
    for cmd in (fit, test, diagnostic):
        cmd.add_argument("--batch-size", type=positive, default=32)
        cmd.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.command == "list":
        print("\n".join(PRESETS))
    else:
        report = train(args) if args.command == "train" else evaluate(args)
        print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
```

<a id="tests-source"></a>

### 任务测试

#### `PLAN-012/graph_tasks/test_graph_tasks.py`

```python
import heapq
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from graph_tasks.coloring import Coloring
from graph_tasks.common import Graph, Instance
from graph_tasks.config import Config
from graph_tasks.evaluate import evaluate, generator, local_color_probe
from graph_tasks.intervention import Intervention
from graph_tasks.model import GraphLoop, ModelConfig
from graph_tasks.path import WeightedPath
from graph_tasks.run import main, train
from graph_tasks.paired import paired_probe


def cpu(seed):
    return generator("cpu", seed)


class TaskTests(unittest.TestCase):
    def test_coloring_rejects_distance_filters_across_evaluators(self):
        cfg = Config(Coloring(), ModelConfig(8, 2), 6, 3)
        model = GraphLoop(cfg.task, cfg.model)
        for error_mode in ("below_optimal", "underestimate", "overestimate"):
            invalid = replace(cfg, error_mode=error_mode)
            with self.subTest(error_mode=error_mode):
                with self.assertRaisesRegex(ValueError, "Coloring requires error_mode='any'"):
                    invalid.validate()
                with self.assertRaisesRegex(ValueError, "Coloring requires error_mode='any'"):
                    evaluate(model, invalid, "continuous", 6, 3, 1, "dev", "cpu", swapped=True)
                with self.assertRaisesRegex(ValueError, "Coloring requires error_mode='any'"):
                    paired_probe({"C": (model, "continuous")}, invalid, 6, 3, 1, "dev", "cpu")

    def test_eval_cli_uses_and_reports_its_own_perturbation(self):
        cfg = Config(Coloring(), ModelConfig(8, 2), 6, 3, batch_size=8,
                     swap_mode="gaussian_noise", noise_scale=0., swap_probability=0., swap_after_round=2)
        model = GraphLoop(cfg.task, cfg.model)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "model.pt"
            torch.save(dict(config=cfg.as_dict(), training="self_correction", channel="continuous",
                            model=model.state_dict()), ckpt)
            def evaluate_cli(probe, *args):
                argv = ["graph_tasks", "eval", str(ckpt), "--batches", "1", "--probe", probe, *args]
                with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()) as output:
                    main()
                report = json.loads(output.getvalue())["evaluation"]
                self.assertEqual(report["probe"], probe)
                return report

            with self.assertRaisesRegex(ValueError, "Coloring requires error_mode='any'"):
                evaluate_cli("swap", "--error-mode", "below_optimal")
            self.assertEqual(evaluate_cli("clean")["perturbation"], {"mode": "none"})
            default = evaluate_cli("swap")["perturbation"]
            self.assertEqual((default["mode"], default["swap_probability"], default["after_round"]),
                             ("semantic_swap", 0.5, "random"))
            for mode in ("same_readout_swap", "gaussian_noise"):
                args = ("--noise-scale", "0") if mode == "gaussian_noise" else ()
                report = evaluate_cli("swap", "--swap-mode", mode, "--swap-probability", "1",
                                      "--after-round", "1", "--cross-slot-pool", *args)
                params = report["perturbation"]
                self.assertEqual((params["mode"], params["after_round"], params["cross_slot_pool"]), (mode, 1, True))
                self.assertEqual(params["noise_scale"], 0. if args else None)
                self.assertEqual(report["interventions"]["changed_readout"], 0)
            local = evaluate_cli("local-color")["perturbation"]
            self.assertEqual((local["mode"], local["after_round"]), ("symbolic_color_restart", 0))
            natural = evaluate_cli("natural-color")["perturbation"]
            self.assertEqual((natural["mode"], natural["donor_filter"]), ("natural_color_swap", "solved_graph"))
            paired = evaluate_cli("paired-swap", "--compare", str(ckpt))
            self.assertEqual(paired["perturbation"]["mode"], "semantic_swap")
            self.assertIn("common", paired["coverage"])

    def test_one_hop_handover_can_hide_a_required_distance_update(self):
        from graph_tasks.intervention import Planned
        from loop_grid.corruption import Swap

        # Two paths s--u--v differ only in w(s,u). A substitution at u makes
        # the messages available to v identical on pass two, despite two labels.
        task = WeightedPath(edge_max=3)
        edges = torch.tensor([[[1, 0], [0, 2], [1, 0]]]).expand(2, -1, -1)
        weights = torch.tensor([[[3, 0], [3, 1], [1, 0]], [[1, 0], [1, 1], [1, 0]]])
        start = torch.tensor([[0, task.infinity, task.infinity]]).expand(2, -1)
        g = Graph(edges, weights, start, start == 0, torch.zeros_like(start).float())
        _, trace = task.oracle(g, 2)
        self.assertEqual(trace[1, :, 2].tolist(), [4, 2])
        mask = torch.zeros_like(start, dtype=torch.bool)
        mask[0, 1] = True
        swap = Planned(Swap(1, mask, mask, torch.ones_like(start)))
        model = GraphLoop(task, ModelConfig(12, 2))
        for channel in ("continuous", "discrete"):
            logits = model(g, 2, channel, swap)
            torch.testing.assert_close(logits[1, 0, 2], logits[1, 1, 2])

    def test_label_histogram_and_graph_strata(self):
        cfg = Config(WeightedPath(), ModelConfig(12, 2), 2, 3, steps=2, batch_size=8)
        model, stats = train(cfg, "continuous", "normal", "cpu")
        counts = stats["training_label_counts"]
        self.assertEqual(sum(counts), 2*8*3*3)
        self.assertEqual(counts[0], 0)  # source was excluded from the loss
        r = evaluate(model, cfg, "continuous", 3, 4, 2, "dev", "cpu", swapped=True,
                     label_counts=counts, min_frequency=sum(counts)+1)
        for row in r["clean"]:
            self.assertEqual(row["in_frequent_graphs"], 0)
            self.assertIsNone(row["in_frequent_graph_solved_rate"])
            self.assertEqual(row["out_frequent_graphs"], 16)
            self.assertEqual(row["in_id_bound_nodes"]+row["out_id_bound_nodes"], row["nodes"])
            self.assertEqual(row["graph_solved_rate"], row["solved_graphs"]/16)
        for x in r["regional_errors"]:
            self.assertEqual(x["dirty_wrong"]-x["clean_wrong"], x["new_errors"]-x["errors_removed"])

    def test_natural_color_cohorts_use_intact_and_matched_substitution(self):
        n, b = 4, 9
        neighbors = torch.tensor([[1,3], [0,2], [1,3], [0,2]]).expand(b,-1,-1)
        ids = (torch.arange(n).remainder(2)[None, :] + torch.arange(b)[:, None]) % 3
        graph = Graph(neighbors, torch.ones_like(neighbors), torch.full_like(ids,3),
                      torch.zeros_like(ids,dtype=torch.bool), ids.float())
        instance = Instance(graph, ids, None)
        class Echo(torch.nn.Module):
            def forward(self, g, rounds, channel, intervention=None):
                state = g.priority.long()
                writes = []
                for t in range(1, rounds+1):
                    writes.append(F.one_hot(state, 3).float())
                    if intervention is not None and t == intervention.after_round:
                        state = intervention.plan(state).replace(state)
                return torch.stack(writes)
        cfg = Config(Coloring(), ModelConfig(), n, 3, batch_size=b)
        with patch.object(Coloring, "sample", return_value=instance):
            result = paired_probe({"C":(Echo(),"continuous"), "D":(Echo(),"continuous")}, cfg, n, 3, 1,
                                  "dev", "cpu", natural_color=True, boundary=1)
        self.assertEqual(result["coverage"]["common"]["rate"], 1.)
        for row in result["results"]:
            self.assertEqual(row["identity_retained"], b)
            self.assertEqual(row["unrelated_different_from_intact"], 0)
            self.assertEqual(row["solved"], 0 if row["arm"] == "conflict" else b)

    def test_grid_topology_and_dijkstra(self):
        task = WeightedPath()
        for side in (2, 4, 6):
            batch = task.sample(side, 2, 4, cpu(99))
            g = batch.graph
            for b in range(4):
                edges = [dict((int(v), int(w)) for v, w in zip(vs, ws) if w)
                         for vs, ws in zip(g.neighbors[b], g.weights[b])]
                self.assertEqual(sum(map(len, edges)), 4 * side * (side - 1))
                for u, adjacent in enumerate(edges):
                    for v, weight in adjacent.items():
                        self.assertEqual(abs(u % side - v % side) + abs(u // side - v // side), 1)
                        self.assertEqual(edges[v][u], weight)
                source = g.fixed[b].nonzero().item()
                dist = [float("inf")] * len(edges)
                dist[source] = 0
                queue = [(0, source)]
                while queue:
                    dv, v = heapq.heappop(queue)
                    if dv == dist[v]:
                        for u, cost in edges[v].items():
                            if dv + cost < dist[u]:
                                dist[u] = dv + cost
                                heapq.heappush(queue, (dist[u], u))
                self.assertEqual(batch.solution[b].tolist(), dist)
        with self.assertRaises(ValueError):
            WeightedPath(max_distance=8).validate(6)

    def test_synchronous_improvements_and_hold(self):
        task = WeightedPath(edge_max=5, max_distance=20)
        # 0 -> 1 is expensive; 0 -> 2 -> 3 -> 1 becomes available at t=3.
        g = Graph(torch.tensor([[[1, 2], [0, 3], [0, 3], [1, 2]]]),
                  torch.tensor([[[5, 1], [5, 1], [1, 1], [1, 1]]]),
                  torch.tensor([[0, 21, 21, 21]]), torch.tensor([[True, False, False, False]]),
                  torch.zeros(1, 4))
        final, trace = task.oracle(g, 5)
        self.assertEqual(trace[:, 0].tolist(), [[0, 5, 1, 21], [0, 5, 1, 2], [0, 3, 1, 2],
                                               [0, 3, 1, 2], [0, 3, 1, 2]])
        torch.testing.assert_close(task.oracle(g, 1)[0], final)
        problem = Instance(g, final, trace)
        first = task.round_counts(problem, 0, g.initial, g.initial)
        self.assertEqual((first["finite_nodes"], first["finite_correct"]), (2, 0))
        self.assertEqual((first["infinity_nodes"], first["infinity_correct"]), (1, 1))
        self.assertEqual(task.scores(first)["step_accuracy"], 1 / 3)
        clean = task.round_counts(problem, 2, trace[2], trace[1])
        self.assertEqual(task.scores(clean)["finite_step_accuracy"], 1)
        self.assertIsNone(task.scores(clean)["infinity_step_accuracy"])
        self.assertEqual((clean["updates"], clean["ready_updates"], clean["threatened"]), (1, 1, 0))
        damaged = trace[1].clone()
        damaged[0, 3] = task.infinity
        counts = task.round_counts(problem, 2, trace[2], damaged)
        self.assertEqual(counts["ready_updates"], 0)
        self.assertGreater(counts["threatened"], 0)
        self.assertEqual(counts["threatened"], counts["threatened_correct"])

    def test_coloring_witness_clues_and_alternatives(self):
        for density in (0.0, 0.4, 1.0):
            task = Coloring(edge_probability=density)
            instance = task.sample(11, 4, 12, cpu(13))
            g, sol = instance.graph, instance.solution
            self.assertTrue((task.conflicts(g, sol) == 0).all())
            self.assertTrue((g.initial[g.fixed] == sol[g.fixed]).all())
            self.assertTrue((g.initial[~g.fixed] == task.colors).all())
            for b in range(12):
                reached = {0}
                for _ in range(10):
                    reached |= {int(v) for i in reached for v in g.neighbors[b, i][g.weights[b, i].bool()]}
                self.assertEqual(len(reached), 11)
            # Constraint supervision has no dependence on a reference color label.
            logits = torch.randn(2, 12, 11, task.colors, requires_grad=True)
            loss = task.loss(logits, instance)
            torch.testing.assert_close(loss, task.loss(logits, replace(instance, solution=(sol + 1) % task.colors)))
            loss.backward()
            self.assertGreater(logits.grad.abs().sum().item(), 0)
            self.assertEqual(logits.grad[:, g.fixed].abs().sum().item(), 0)

    def test_one_actual_semantic_error_per_graph(self):
        for task, size in ((WeightedPath(), 3), (Coloring(), 10)):
            instance = task.sample(size, 4, 32, cpu(123))
            ids = instance.trace[1] if instance.trace is not None else instance.solution
            event = Intervention(task, instance, 4, 1., cpu(45), after_round=2)
            swap = event.plan(ids)
            changed = swap.replace(ids)
            self.assertGreater(swap.applied.sum().item(), 0)
            self.assertTrue((swap.requested.sum(-1) == 1).all())
            self.assertFalse((swap.applied & instance.graph.fixed).any())
            torch.testing.assert_close(changed != ids, swap.applied)
            if isinstance(task, Coloring):
                self.assertTrue((task.conflicts(instance.graph, changed)[swap.applied] > 0).all())
            else:
                self.assertTrue((changed[swap.applied] != instance.trace[1][swap.applied]).all())
            self.assertFalse(event.plan(torch.zeros_like(ids)).applied.any())

    def test_permutation_and_cross_round_gradients(self):
        task = Coloring()
        g = task.sample(8, 2, 3, cpu(12)).graph
        order = torch.tensor([6, 4, 2, 0, 7, 5, 3, 1])
        permuted = Graph(order.argsort()[g.neighbors[:, order]], g.weights[:, order],
                         g.initial[:, order], g.fixed[:, order], g.priority[:, order])
        for channel, gradient, linked in (("discrete", "full", False), ("continuous", "full", True),
                                          ("continuous", "detach", False)):
            model = GraphLoop(task, ModelConfig(16, 2, gradient))
            writes = []
            handle = model.readout.register_forward_pre_hook(lambda _, args: writes.append(args[0]))
            logits = model(g, 2, channel)
            handle.remove()
            grad, = torch.autograd.grad(logits[-1, :, :, 0].sum(), writes[0], allow_unused=True)
            self.assertEqual(grad is not None and grad.abs().sum().item() > 0, linked)
            torch.testing.assert_close(model(permuted, 2, channel), logits[:, :, order], atol=1e-5, rtol=1e-5)

    def test_coloring_repair_probe_and_no_legal_alternative(self):
        class Echo(torch.nn.Module):
            def forward(self, graph, rounds, channel, start):
                return F.one_hot(start, 3).float().expand(rounds, -1, -1, -1)

        for n, p, has_pairs in ((3, 1., False), (8, 0., True)):
            task = Coloring(edge_probability=p, clue_fraction=0)
            cfg = Config(task, ModelConfig(8, 2), n, 2, batch_size=8)
            report = local_color_probe(Echo(), cfg, "continuous", n, 1, 1, "dev", "cpu")
            self.assertEqual(report["conflict"][0]["eligible_graphs"], 8)
            self.assertEqual(report["conflict"][0]["locally_valid"], 0)
            self.assertEqual(report["intact"][0]["globally_valid"], 8)
            c = report["legal_change"][0]
            self.assertEqual(c["eligible_graphs"] > 0, has_pairs)
            self.assertEqual(c["eligible_graphs"], c["globally_valid"])

    def test_four_conditions_same_weights_on_larger_graphs(self):
        for task, size, larger in ((WeightedPath(max_distance=20), 2, 4), (Coloring(), 6, 10)):
            cfg = Config(task, ModelConfig(12, 2), size, 3, steps=1, batch_size=6, eval_batches=1)
            for channel in ("discrete", "continuous"):
                for training in ("normal", "self_correction"):
                    model, stats = train(cfg, channel, training, "cpu")
                    self.assertTrue(0 <= stats["last_batch_loss"] < 100)
                    self.assertGreater(stats["last_grad_norm"], 0)
                    self.assertEqual(stats["max_grad_norm"], stats["last_grad_norm"])
                    report = evaluate(model, cfg, channel, larger, 4, 1, "dev", "cpu", swapped=True)
                    self.assertEqual(len(report["clean"]), 4)
                    self.assertEqual(len(report["swapped"]), 4)
                    self.assertEqual(set(report["completion"]), {"clean", "swapped"})
                    clone = GraphLoop(task, cfg.model)
                    clone.load_state_dict(model.state_dict())
                    self.assertEqual(evaluate(clone, cfg, channel, larger, 4, 1, "dev", "cpu", swapped=True), report)

    def test_whole_graph_completion_loss_and_recovery(self):
        # Columns are graphs; the third graph first succeeds at the last observation.
        success = torch.tensor([[1, 0, 0, 0, 1], [0, 1, 0, 0, 1],
                                [1, 1, 0, 0, 1], [1, 0, 1, 0, 1]], dtype=torch.bool)
        for task, size in ((WeightedPath(), 3), (Coloring(clue_fraction=0), 6)):
            cfg = Config(task, ModelConfig(8, 2), size, 4, batch_size=5)
            instance = task.sample(size, 4, 5, cpu(21))
            if isinstance(task, Coloring):
                good = (instance.solution + 1) % task.colors  # different valid coloring
                bad = torch.zeros_like(good)
            else:
                good, bad = instance.solution, instance.graph.initial
            ids = torch.where(success.unsqueeze(-1), good, bad)

            class Scripted(torch.nn.Module):
                def forward(self, graph, rounds, channel, event):
                    return F.one_hot(ids[:rounds], task.vocab).float()

            with patch.object(type(task), "sample", return_value=instance):
                summary = evaluate(Scripted(), cfg, "continuous", size, 4, 2, "id", "cpu")["completion"]["clean"]
                one = evaluate(Scripted(), cfg, "continuous", size, 1, 1, "id", "cpu")["completion"]["clean"]
            expected = [(1, 2), (2, 4), (4, None), (None, None), (1, None)] * 2
            self.assertEqual([(g["first_solved_round"], g["first_lost_round"]) for g in summary["by_graph"]], expected)
            self.assertEqual(summary["first_solved_counts"], [4, 2, 0, 2])
            self.assertEqual(summary["never_solved_rate"], 0.2)
            self.assertEqual(summary["observed_after_first_solve"], 6)
            self.assertEqual(summary["loss_rate_after_solving"], 2 / 3)
            self.assertIsNone(one["loss_rate_after_solving"])

    def test_nonfinite_gradient_stops_before_optimizer_step(self):
        cfg = Config(WeightedPath(), ModelConfig(8, 2), 2, 2, steps=1, batch_size=2)
        original_loss = WeightedPath.loss

        def with_nan_gradient(task, logits, instance):
            logits.register_hook(lambda grad: torch.full_like(grad, float("nan")))
            return original_loss(task, logits, instance)

        with patch.object(WeightedPath, "loss", with_nan_gradient), patch.object(torch.optim.AdamW, "step") as step:
            with self.assertRaisesRegex(FloatingPointError, "Nonfinite gradient norm at step 1"):
                train(cfg, "continuous", "normal", "cpu")
            step.assert_not_called()

    def test_one_graph_clean_eval_and_donor_requirement(self):
        cfg = Config(WeightedPath(), ModelConfig(8, 2), 3, 3, batch_size=1)
        cfg.validate()
        m = GraphLoop(cfg.task, cfg.model)
        clean = evaluate(m, cfg, "continuous", 4, 1, 1, "dev", "cpu")
        self.assertEqual(clean["clean"][0]["nodes"], 15)
        with self.assertRaisesRegex(ValueError, "batch_size"):
            evaluate(m, cfg, "continuous", 4, 2, 1, "dev", "cpu", swapped=True)


if __name__ == "__main__":
    unittest.main()
```

#### `PLAN-012/beyond_tasks/test_beyond.py`

```python
import unittest

import torch
from torch.nn import functional as F

from beyond_tasks import PRESETS, fsc, kg, make_world, polynomial
from beyond_tasks.model import BeyondLoop, ModelConfig
from beyond_tasks.tasks import Batch
from beyond_tasks.intervention import MRExchange, candidate_pairs, continuations
from beyond_tasks.probe import three_endpoint_batch, outcomes


class BeyondTests(unittest.TestCase):
    def test_native_readout_requires_both_halves_and_preserves_clean_graph(self):
        from torch.nn import Identity
        q = Batch(torch.tensor([[1, 3, 4], [2, 2, 2]]), torch.tensor([3, 3]),
                  torch.tensor([[1, 4, 6], [2, 5, 0]]))
        pool, _ = candidate_pairs(make_world("poly-11", 1), q, 1, three=True)
        state = torch.zeros(2, 4, 11)
        state[0, 1, 4] = state[1, 1, 3] = 1
        def select():
            event = MRExchange(q, 1, "prefix_pos", 1, pool, 1., torch.Generator().manual_seed(9),
                               require_decoded=True)
            return event, event.apply(state, q.lengths, Identity())
        event, unchanged = select()
        self.assertEqual(event.counts["available"], 0)
        torch.testing.assert_close(state, unchanged)
        state[1, 1, 5] = 2
        event, changed = select()
        self.assertEqual(event.rows.tolist(), [0, 1])
        self.assertEqual(changed[:, 1].argmax(-1).tolist(), [5, 4])
        self.assertEqual(state[:, 1].argmax(-1).tolist(), [4, 5])

    def test_matched_and_fixed_budgets_protect_completed_examples(self):
        world = make_world("poly-11", 1)
        q = world.sample(torch.tensor([3, 3, 5, 5]), torch.Generator().manual_seed(6))
        pool = ~torch.eye(4, dtype=torch.bool)
        pool &= q.lengths[:, None] == q.lengths
        model = BeyondLoop(world.symbols, ModelConfig("mr", 16, 2, 1))
        def event(probability):
            return MRExchange(q, 1, "eq", 3, pool, probability, torch.Generator().manual_seed(8))
        normal = model(q.tokens, q.lengths)
        idle, writes = model(q.tokens, q.lengths, intervention=event(0.), return_states=True)
        torch.testing.assert_close(idle, normal, rtol=0, atol=0)
        torch.testing.assert_close(writes[2, :2], writes[-1, :2], rtol=0, atol=0)
        matched = event(1.)
        dirty = model(q.tokens, q.lengths, intervention=matched)
        self.assertEqual(matched.rows.tolist(), [2, 3])
        torch.testing.assert_close(dirty[:2], normal[:2], rtol=0, atol=0)
        fixed = event(1.)
        model(q.tokens, q.lengths, rounds=4, intervention=fixed)
        self.assertEqual(fixed.rows.tolist(), [0, 1, 2, 3])

    def test_detached_donor_preserves_other_slots(self):
        world = make_world("poly-11", 1)
        q = world.sample(torch.tensor([4, 4]), torch.Generator().manual_seed(4))
        mask = torch.tensor([[False, True], [False, False]])
        e = MRExchange(q, 1, "prefix_pos", 1, mask, 1., torch.Generator().manual_seed(1), position=2)
        state = torch.randn(2, 5, 3, requires_grad=True)
        out = e.apply(state, q.lengths, None)
        torch.testing.assert_close(out[0, 2], state[1, 2])
        out[0].sum().backward()
        self.assertEqual(state.grad[0, 2].abs().sum(), 0)
        self.assertEqual(state.grad[1].abs().sum(), 0)
        self.assertTrue((state.grad[0, 1] == 1).all())

    def test_three_distinct_endpoints_and_other(self):
        w = make_world("poly-11", 1)
        q = Batch(torch.tensor([[1, 3, 4], [2, 2, 2]]), torch.tensor([3, 3]),
                  torch.tensor([[1, 4, 6], [2, 5, 0]]))
        cf, legal = continuations(w, q, 1, torch.tensor([0]), torch.tensor([1]))
        self.assertEqual(cf.item(), 10)
        self.assertTrue(legal.item())
        pools, _ = candidate_pairs(w, q, 1, three=True)
        self.assertTrue(pools[0, 1])
        goals = torch.tensor([[6, 0, 10]]).repeat(4, 1)
        new = torch.nn.functional.one_hot(torch.tensor([6, 0, 10, 2]), 11).float()
        result = outcomes(torch.zeros_like(new), new, goals, torch.ones(4, dtype=torch.bool))
        self.assertEqual([result[k] for k in ("recipient", "donor", "counterfactual", "other")], [1]*4)

    def test_sparse_invalid_and_composite_collisions_are_excluded(self):
        w = make_world("poly-30", 1)
        q = Batch(torch.tensor([[0, 1, 5], [3, 2, 5]]), torch.tensor([3, 3]),
                  torch.tensor([[0, 1, 6], [3, 7, 6]]))
        candidates, counts = candidate_pairs(w, q, 1)
        self.assertFalse(candidates.any())
        self.assertEqual(counts["coalesced_pairs"], 2)
        from beyond_tasks.tasks import World
        # Each state permits only its own relation, both underlying maps are identity.
        w = World(torch.tensor([[0, 0], [1, 1]]), torch.tensor([[0], [1]]), 2)
        q = Batch(torch.tensor([[0, 2, 2], [1, 3, 3]]), torch.tensor([3, 3]),
                  torch.tensor([[0, 0, 0], [1, 1, 1]]))
        candidates, counts = candidate_pairs(w, q, 1)
        self.assertFalse(candidates.any())
        self.assertEqual(counts["illegal_suffix_pairs"], 2)
        sample, _, counts = three_endpoint_batch(w, 3, 1, 4, torch.Generator().manual_seed(2))
        self.assertIsNone(sample)
        self.assertEqual(counts["used"], 0)

    def test_all_paper_presets_and_answer_traces(self):
        self.assertEqual((len(polynomial.PRESETS), len(fsc.PRESETS), len(kg.PRESETS)), (8, 8, 6))
        lengths = torch.tensor([2, 4, 9])
        for name in PRESETS:
            with self.subTest(name=name):
                world = make_world(name, 42)
                states, operators = world.transitions.shape
                if name in polynomial.PRESETS:
                    modulus, = polynomial.PRESETS[name]
                    expected = [[(s * x + 1) % modulus for x in range(1, modulus)] for s in range(modulus)]
                    self.assertEqual(world.transitions.tolist(), expected)
                else:
                    ranks = [column.unique().numel() for column in world.transitions.T]
                    if name in kg.PRESETS:
                        _, relations, degree = kg.PRESETS[name]
                        self.assertEqual((states, operators), (100, relations))
                        self.assertEqual(ranks, [states] * relations)
                        self.assertTrue(all(row.unique().numel() == degree for row in world.allowed))
                    else:
                        s, f, alpha = fsc.PRESETS[name]
                        self.assertEqual((states, operators), (s, f))
                        self.assertEqual(ranks.count(s), int(f * alpha))
                batch = world.sample(lengths, torch.Generator().manual_seed(17))
                for row, length in enumerate(lengths.tolist()):
                    state = batch.tokens[row, 0].item()
                    for t in range(1, length):
                        token = batch.tokens[row, t].item()
                        op = token - world.operator_offset
                        self.assertIn(op, world.allowed[state].tolist())
                        state = world.transitions[state, op].item()
                        self.assertEqual(state, batch.trace[row, t].item())
                    self.assertEqual(state, batch.answers[row].item())
                    self.assertTrue((batch.tokens[row, length:] == world.symbols).all())
                    self.assertTrue((batch.trace[row, length:] == -1).all())

    def test_mixed_lengths_match_individual_forwards_and_backpropagate(self):
        world = make_world("kg-r10-d5", 9)
        batch = world.sample(torch.tensor([2, 5]), torch.Generator().manual_seed(31))
        for mode in ("mr", "dr"):
            model = BeyondLoop(world.symbols, ModelConfig(mode, 16, 2, 2))
            self.assertEqual(model.readout.weight is model.embedding.weight, mode == "dr")
            rounds = None if mode == "mr" else 3
            writes = []
            hook = model.blocks[-1].register_forward_hook(lambda module, args, out: writes.append(out))
            logits = model(batch.tokens, batch.lengths, rounds)
            hook.remove()
            self.assertEqual(len(writes), 5 if mode == "mr" else 3)
            gradient, = torch.autograd.grad(F.cross_entropy(logits, batch.answers), writes[0])
            self.assertGreater(gradient.abs().sum().item(), 0)
            for i, n in enumerate(batch.lengths.tolist()):
                single = model(batch.tokens[i:i + 1, :n], batch.lengths[i:i + 1], rounds)
                torch.testing.assert_close(single[0], logits[i])

    def test_future_tokens_and_dr_padding_keys_are_invisible(self):
        tokens = torch.tensor([[0, 3, 4, 1], [0, 3, 6, 2]])
        for mode in ("mr", "dr"):
            model = BeyondLoop(9, ModelConfig(mode, 16, 2, 2))
            writes = []
            hook = model.blocks[-1].register_forward_hook(lambda module, args, out: writes.append(out))
            model(tokens, torch.tensor([4, 4]), 3)
            hook.remove()
            for write in writes:
                torch.testing.assert_close(write[0, :2], write[1, :2])
            if mode == "dr":
                # Rows agree at real positions and disagree at all masked input slots.
                pred = model(tokens, torch.tensor([2, 2]), 3)
                torch.testing.assert_close(pred[0], pred[1])
```
