# Loop Transformer 在 CLRS BFS 上的算法泛化与状态恢复研究





## 1. 核心结论

1. 仅看CLRS确定性父节点标签，会低估部分模型的BFS语义能力。C seed1234在n128、4轮下，Exact整图正确率16.50%，但Semantic整图正确率100%；3,529个父节点不匹配全部是合法替代父节点。
2. 不能将所有错误都归为择父差异。A在n128的三个seed语义整图正确率均为0；C42/C2025在4轮时也存在真实无效Parent。
3. 指标会改变模型排序。n64四轮Exact均值为A>B>C，而Semantic均值为B>A>C。n128四轮两套指标的组均值均以C最高，但seed方差很大。
4. 更多递归可能恢复状态，也可能损伤正确状态。C2025在n128的Semantic FS由4轮16.31%升至12轮90.33%；C1234却从100%降至98.34%。C组在n32的语义整图均值也从100%降为96.29%。
5. Phase 6已实际执行干预，确认特定状态污染后可恢复，并发现Parent读取和部分模型hidden反馈的条件性因果贡献。但没有证明独立于重新计算的内部“错误检测—修复”机制。
6. 当前A/B/C不是机制单因素实验。A/B容量不同，A/C还存在teacher forcing、连续反馈、hidden反馈和噪声的差异。不能直接把组间差距归因于self-correction或latent连续性。

## 2. 研究目标与论文关系

参考论文为《Unlocking Out-of-Distribution Generalization in Transformers via Recursive Latent Space Reasoning》（arXiv:2510.14095）。本项目将递归Transformer、逐步算法状态监督、离散/连续反馈及污染恢复思想迁移到CLRS BFS。

需要回答的研究问题有三层：

- **性能层：**n32训练后，能否在n64/n128图上正确运行BFS？
- **状态层：**能否产生正确逐步轨迹、保持完成状态、恢复受损状态？
- **机制层：**恢复来自局部修复、持续传播、从原输入重新计算，还是这些过程的组合？

研究定义与当前实现应分开表述：

|组别|研究定义|当前BFS实际实现|
|---|---|---|
|A|Recurrence + algorithmic supervision + discrete feedback，无专门纠错训练|离散Parent/Reach反馈；逐步teacher forcing；无污染|
|B|A基础上增加离散状态污染恢复训练|离散Parent/Reach替换；teacher forcing；容量大于A|
|C|连续状态版本的self-correction扩展|Parent softmax、Reach sigmoid、hidden跨轮反馈；自由递归训练；hidden Gaussian噪声|

本任务更换了图输入编码器、Parent/Reach任务头与BFS教师轨迹，还使用双向图注意力；C的连续hidden污染属于研究扩展。因此应称“对齐可迁移配置的BFS方法迁移”，不能称为原论文DAG实验的逐项严格复现，也不能称C为论文已经报告的实验组合。

## 3. BFS任务、数据与Ground Truth

### 3.1 任务含义

输入是图G及源点s。模型输出每个节点的Parent与Reach：Reach表示是否从s可达；Parent给出一条最短路径上的前驱。多个前驱可能同样合法，而CLRS按固定遍历顺序给出唯一canonical标签。

**n是节点数，不是递归次数。**同样n的图可能有不同BFS深度。大图不一定需要更多层扩展；当前较密图的最短路径通常较短。

### 3.2 当前图分布与标签约定

使用CLRS官方BfsSampler。采样器默认无向Erdős–Rényi图、p=0.5、随机源点；真实测试adj已检查对称。图方向规则仍按adj[u,v]表示u→v实现独立验证。表示中的自环不改变最短距离。

初始Parent为self pointer，只有源点Reach=1；源点和不可达节点最终保留self pointer。官方hint包含初态与逐层状态。每张图用有效length定位最终标签，不能误用padding末尾。

### 3.3 固定数据划分

|划分|节点规模|图数|数据Seed|用途|
|---|---:|---:|---:|---|
|Training|32|50,000|710003|固定图集，多epoch重复训练|
|Validation|128|1,000|810003|训练中监测OOD表现|
|Test|32|1,024|910003|同规模测试|
|Test|64|1,024|910003|规模外推|
|Test|128|1,024|910003|更大规模外推，Phase3/5共同使用|

三个模型seed是42、1234、2025，区别于数据seed。组间共享固定数据，模型初始化及训练随机性随seed变化。n32测试集有3个不可达节点，n64/n128没有不可达节点；后两者不能报告不可达准确率100%，应记NA。

n128固定测试中996张图的最大可达距离为2，28张为3。随n增加，平均度、token数量和位置范围变化，但深度未相应显著增加。所以本实验主要考察这个图分布上的规模泛化，不能直接推广为长链算法深度泛化。

## 4. 模型每一轮

### 4.1 递归状态

每轮状态表示为S_t=(P_t,R_t,H_t)。P_t为各节点指向各候选Parent的分布/one-hot矩阵，R_t为Reach概率/二值状态，H_t为hidden。初始P_0=单位矩阵、R_0=source标记、H_0=0。

### 4.2 图输入与状态编码

每节点先把五个特征映射为base：source标记、位置、当前Reach、degree/n、Parent对角值。随后合并：

1. 节点自身base；
2. 邻接聚合adj @ base / degree；
3. Parent读取P_t @ base；
4. 当前Reach与source显式特征。

C额外叠加hidden_input(H_t)。这些特征送入共享TransformerEncoder，每一轮使用同一套参数。原图和source不是只在开始读一次，而是每轮继续注入。

### 4.3 输出与反馈

Parent logits由Q(z)K(z)^T/√hidden及edge bias组成。edge bias读取adj、单位矩阵和当前Parent分布。Reach由独立头预测。

- A/B：Parent argmax后转one-hot，Reach按logit>0离散化，下一轮hidden为0。
- C：Parent softmax、Reach sigmoid，encoder输出z作为下一轮hidden。

Parent候选维度随节点数动态变化，没有把输出类别固定为n32；这是同一checkpoint可以在n64/128运行的结构基础。

### 4.4 监督范围

逐轮监督Parent/Reach预测，目标为下一步官方hint。每步loss=Parent交叉熵+Reach二元交叉熵，两项默认权重均为1；分别对节点/batch平均，再对循环平均。

**没有hidden向量的直接Ground Truth损失。**C的hidden受逐轮readout及后续递归loss间接约束。因此可以说有逐步算法状态监督，但不能把实现描述成对隐藏向量逐元素监督，也不能直接等同于原论文所有latent supervision细节。

A/B训练每轮重新送入教师状态（B可能污染），C训练保留模型自己产生的反馈。它们训练输入分布不同；推理时三组均从initial自由递归。

## 5. 实际训练配置与循环预算

|参数|A|B|C|
|---|---|---|---|
|Transformer层数|2|4|2|
|Hidden size|256|384|256|
|Attention heads|16|16|16|
|反馈|离散Parent/Reach|离散Parent/Reach|连续Parent/Reach + hidden|
|训练状态来源|Teacher forcing|Teacher forcing|自由递归|
|污染|无|Parent/Reach字段替换|hidden Gaussian|

共同配置：训练n32、50,000图、batch32、100 epoch、156,300次更新；AdamW，lr=0.001，betas=(0.9,0.999)，eps=1e−8，weight_decay=0.01；无scheduler、无gradient clipping；float32，matmul_precision=medium，eager执行。注意力和残差dropout均为0.1；使用DeBERTa相对位置编码、双向注意力。最终评测batch16，eval关闭dropout。

B/C以0.05概率启用污染batch。候选节点是当前教师状态中新到达节点，候选位置以0.5概率被选。B将Parent随机替换为[0,n)索引并随机替换Reach，允许抽到原值，因此实际损坏率不等于名义选择率。C在实际反馈hidden上加入Gaussian噪声：每节点RMS尺度下限0.1，乘sigma=0.1；并非直接给parent均值加噪声。

训练循环数为max(1,当前batch最大有效hint长度−1)。较短轨迹在batch剩余步使用终态目标；terminal_extension=0，无另加随机终态延长。后者若新增应是独立消融。

历史评测主预算为max(1,数据最大有效hint长度−1)+1。当前测试n32是5轮，n64/n128是4轮。Phase5按统一协议以4轮为正式主表、12轮为诊断，并与历史curve相同轮数逐项对照。**Loop0是初始状态，Loop1是执行一次step之后。**没有学习型停止头，也没有默认状态稳定即停机制。

## 6. 训练拟合、Validation与Checkpoint稳定性

训练n32而验证n128，因此“验证较低、n32 Test接近100%”并不矛盾，不能直接断定评测脚本有错。验证本身是OOD验证；若要分析经典过拟合，应另外保留ID验证集。

历史九模型仅保留epoch100 last.pt，未保存每epoch或validation-best权重。可以读取历史验证峰值，但不能重新得到峰值权重、更不能用峰值分数代替Test结果。

|模型|Seed|日志最高Validation Exact FS|首次峰值Epoch|最终Validation Exact FS|
|---|---:|---:|---:|---:|
|A|42|82.50%|93|0%|
|A|1234|31.10%|91|0%|
|A|2025|44.60%|49|0%|
|B|42|14.70%|91|0%|
|B|1234|13.60%|57|0%|
|B|2025|21.80%|48|0%|
|C|42|61.10%|63|1.40%|
|C|1234|40.70%|54|15.60%|
|C|2025|85.10%|71|1.10%|

这说明训练过程中的OOD Exact表现波动明显。它与同一个checkpoint增加Loop产生的状态漂移是不同现象，不能混称“训练不稳定”。Exact变化也未必等于语义变化，因为当时没有逐epoch记录Semantic指标。

Train Total Loss有900条epoch记录。Train Pointer CE、Reach BCE、Train Accuracy、Validation Loss及分项、Gradient Norm均缺失，不能由total反推。C1234的epoch99/100总loss约0.000196/0.001943，但最终验证FS反而上升；仅凭loss异常不能判为梯度爆炸。不同训练路径的loss也不宜直接解释为拟合程度完全匹配。

![历史训练总Loss曲线](C:/Users/lenovo/Documents/pku-self-correction/reports/bfs_analysis_abc/training_loss_vs_epoch.png)

## 7. Exact与Semantic：必须并列报告

|指标|判定内容|分母|
|---|---|---|
|Exact Parent Accuracy|预测Parent与CLRS标签相同|全部节点|
|Exact Reach Accuracy|预测可达性与标签相同|全部节点|
|Exact Joint Node|Parent与Reach同时精确匹配|全部节点|
|Exact Fully Solved|整图全部节点Parent、Reach精确匹配|图数|
|Semantic Parent / Valid Parent|有合法边，父可达且距离恰好减少1|可达非源节点|
|Source Convention Accuracy|源点self pointer|源点|
|Unreachable Convention Accuracy|不可达点self pointer|不可达节点；无样本NA|
|Semantic Reach|预测Reach与独立BFS可达性相同|全部节点|
|Semantic Joint Node|Parent局部合法且Reach正确，含源点/不可达约定|全部节点|
|Semantic BFS Solved|全图所有节点满足语义及Reach约束|图数|

独立队列BFS由原图和source计算距离，不能用预测Parent推导参考距离。若每个可达非源节点的Parent距离严格减1且源点self，整图合法parent链必然回到源点。评测另显式检查预测链；局部节点合法与上游整条链合法不同，分层记录。

节点准确率高不等于整图准确率高。例如128节点中有1个Parent错，Node Accuracy仍99.22%，但该图Exact FS为0。错误之间相关，不能用p^128精确推算FS。

合法非canonical Parent在Exact下计错，在Semantic下计对；两套指标独立命名，不互相替换。均值与样本标准差在三个seed结果之间计算，SD分母为3−1，不把所有图混成一个seed。置信区间与样本SD也不能混称。

## 8. 正式四轮结果

### 8.1 组均值±样本标准差

下表Exact/Semantic均为整图指标，单位为%；12轮仅作额外计算诊断。

|组|n|Loop|Exact FS均值±SD|Semantic FS均值±SD|
|---|---:|---:|---:|---:|
|A|32|4|100.0000 ± 0.0000|100.0000 ± 0.0000|
|B|32|4|99.9023 ± 0.0977|99.9349 ± 0.1128|
|C|32|4|100.0000 ± 0.0000|100.0000 ± 0.0000|
|A|32|12|100.0000 ± 0.0000|100.0000 ± 0.0000|
|B|32|12|99.9023 ± 0.0977|99.9349 ± 0.1128|
|C|32|12|96.0938 ± 3.4333|96.2891 ± 3.2506|
|A|64|4|79.9479 ± 14.4905|86.0677 ± 16.2240|
|B|64|4|72.5586 ± 6.3319|99.7396 ± 0.2458|
|C|64|4|53.2552 ± 38.1263|72.9492 ± 37.8557|
|A|64|12|79.9479 ± 14.4905|86.0677 ± 16.2240|
|B|64|12|72.5586 ± 6.3319|99.7396 ± 0.2458|
|C|64|12|57.4219 ± 37.9284|88.9323 ± 16.3691|
|A|128|4|0.0000 ± 0.0000|0.0000 ± 0.0000|
|B|128|4|0.0000 ± 0.0000|36.3932 ± 34.7566|
|C|128|4|6.0221 ± 9.0780|49.7070 ± 44.3298|
|A|128|12|0.0000 ± 0.0000|0.0000 ± 0.0000|
|B|128|12|0.0000 ± 0.0000|37.2396 ± 33.7367|
|C|128|12|14.5182 ± 10.4753|84.7982 ± 16.9982|

### 8.2 每个Seed：正式4轮

每格为Exact FS / Semantic FS（%）。

|组|Seed|n32|n64|n128|
|---|---:|---:|---:|---:|
|A|42|100.00 / 100.00|64.45 / 67.87|0.00 / 0.00|
|A|1234|100.00 / 100.00|82.23 / 91.31|0.00 / 0.00|
|A|2025|100.00 / 100.00|93.16 / 99.02|0.00 / 0.00|
|B|42|99.90 / 100.00|78.22 / 100.00|0.00 / 69.63|
|B|1234|100.00 / 100.00|65.72 / 99.51|0.00 / 39.26|
|B|2025|99.80 / 99.80|73.73 / 99.71|0.00 / 0.29|
|C|42|100.00 / 100.00|87.89 / 89.16|0.68 / 32.81|
|C|1234|100.00 / 100.00|59.47 / 100.00|16.50 / 100.00|
|C|2025|100.00 / 100.00|12.40 / 29.69|0.88 / 16.31|

### 8.3 每个Seed：额外12轮

每格为Exact FS / Semantic FS（%）。

|组|Seed|n32|n64|n128|
|---|---:|---:|---:|---:|
|A|42|100.00 / 100.00|64.45 / 67.87|0.00 / 0.00|
|A|1234|100.00 / 100.00|82.23 / 91.31|0.00 / 0.00|
|A|2025|100.00 / 100.00|93.16 / 99.02|0.00 / 0.00|
|B|42|99.90 / 100.00|78.22 / 100.00|0.00 / 69.92|
|B|1234|100.00 / 100.00|65.72 / 99.51|0.00 / 39.26|
|B|2025|99.80 / 99.80|73.73 / 99.71|0.00 / 2.54|
|C|42|93.55 / 93.95|94.34 / 96.78|3.03 / 65.72|
|C|1234|100.00 / 100.00|59.38 / 99.90|16.99 / 98.34|
|C|2025|94.73 / 94.92|18.55 / 70.12|23.54 / 90.33|

### 8.4 n128四轮的节点与整图联合视图

Valid Parent分母为可达非源节点，Exact Parent为全部节点；不可直接把两者差当作相同分母的提升。

|组|Seed|Exact Parent %|Valid Parent %|Reach %|Exact FS %|Semantic FS %|
|---|---:|---:|---:|---:|---:|---:|
|A|42|0.7812|0.0000|0.7812|0.0000|0.0000|
|A|1234|29.1687|38.6988|48.9594|0.0000|0.0000|
|A|2025|14.5561|16.8584|19.4138|0.0000|0.0000|
|B|42|81.6048|99.5686|100.0000|0.0000|69.6289|
|B|1234|84.6016|98.5444|100.0000|0.0000|39.2578|
|B|2025|42.9077|69.7158|76.0674|0.0000|0.2930|
|C|42|94.4679|98.7774|100.0000|0.6836|32.8125|
|C|1234|97.3076|100.0000|100.0000|16.5039|100.0000|
|C|2025|90.4480|97.2187|100.0000|0.8789|16.3086|

![三个规模Exact和Semantic整图正确率](C:/Users/lenovo/Documents/pku-self-correction/reports/bfs_phase5/exact_vs_semantic_fs.png)

### 8.5 排序变化

n64四轮：Exact为A79.95% > B72.56% > C53.26%；Semantic为B99.74% > A86.07% > C72.95%。因此原先“A比B好”的结论只适用于标签精确匹配，不能直接等同于BFS语义能力。

n128四轮：C两套指标的组均值都最高；B虽然Exact FS为0，但Semantic均值36.39%，并非完全没有合法BFS输出。C和B的seed方差很大，三个seed不足以得出普遍显著优劣。

n32四轮A/C达到100%，B接近100%。但C十二轮语义均值退化为96.29%，说明完成后的状态保持需要独立评估。

## 9. Phase 3/5：Parent错误与Loop收敛

### 9.1 C seed1234：确定性标签差异的明确实例

n128四轮Exact FS=169/1024=16.5039%，Semantic FS=1024/1024=100%。3,529个Parent mismatch均满足合法边、距离减1及完整链约束。可以说该checkpoint在当前固定测试分布上给出完整合法BFS，但不能说“普遍学会所有BFS”。

12轮Exact FS略升至16.9922%，Semantic FS却下降至98.3398%，17张图受影响、18个节点变无效。只看Exact曲线会错过语义退化。

### 9.2 C seed2025：明显的延迟完成与恢复

四轮Semantic FS=16.3086%，五轮约80.86%，十二轮90.3320%；主要提升发生在4→5。4→12节点端点变化：

|状态变化|节点数|
|---|---:|
|Invalid→Valid|3,210|
|Valid→Invalid|0|
|Invalid→Invalid|407|
|Valid→Valid|127,455|

这证明提升包含真实非法状态减少，不只是合法Parent换成canonical。但端点变化不能证明每一步单调，也不能识别内部错误检测。

### 9.3 C seed42：慢改善且有残余错误

Semantic FS从32.8125%升至65.7227%，Exact FS只从0.6836%升至3.0273%。4→12有927个无效节点变合法，但12轮仍有663个无效Parent，不能将所有失败解释为择父差异。

### 9.4 稳定不等于正确

A42在n128可以稳定维持错误输出。C的某些seed需要更多Loop才能稳定，另一些完成后退化。早期未完成状态应对照同轮hint，不得用终态标签把正常算法进展都称为错误；终态曲线和hint-aligned曲线分别保留。

![九模型终态参照逐轮指标](C:/Users/lenovo/Documents/pku-self-correction/reports/bfs_phase3/bfs_phase3_v2/terminal_convergence.png)

## 10. Phase 6：Read–Compute–Write干预

### 10.1 实验设计与样本边界

九模型全部参与，n128取32张、n32/n64各16张固定图，要求存在深度≥2节点；每图固定一个child和canonical上游parent。选择不依赖模型输出，但采用最早图ID、最小节点ID，不是无偏随机样本。C1234/C2025为先前结果驱动的探索案例。

从自然状态运行4轮后施加21种条件，追加8次更新，共111,168条图×步骤记录。以下paired A/B/C/D是**干预条件名，不是模型组名**。

|条件|上游自身状态|Child状态|用途|
|---|---|---|---|
|paired A|正确|正确|保持对照|
|paired B|错误|局部正确|错误传播|
|paired C|正确|错误|child恢复|
|paired D|错误|错误|联合恢复|
|Pending|正确|self parent、Reach=0|人为未完成状态|

错误parent为深度>0节点的self，确定违反距离约束；正确字段设为合法标签，背景hidden保持不变。对C使用one-hot覆盖会改变熵及字段/hidden一致性，是明确限制。自然clean和natural_bad_child另外保留，避免把人工教师字段覆盖混为自然恢复。

### 10.2 Read、Compute、Write代理

当前模型没有显式的保留门或写入门。每轮无条件计算并写回；“Parent未变”只说明解码结果相同。

- Read：当前parent质量、P@base激活、目标对上游的注意力及hidden幅度。
- Compute：候选Parent/Reach、语义合法性、概率、logit margin、entropy。
- Write：解码字段变化、Parent概率L1变化、合法性升降；合法parent间切换不算语义损伤。

注意力与置信度不能单独证明检测错误。因果证据来自配对路径消融/替换，且仅在该干预与样本内成立。

### 10.3 恢复与错误传播的主要观察

n128追加8步后，paired_D目标局部有效率A三个seed为87.50%、68.75%、87.50%；B为96.875%、84.375%、100%；C均为100%。**这是32张图上的目标节点结果，不是完整1024图Semantic FS，也不是同容量训练因果对比。**

paired_B相对paired_A的额外下游局部错误：第8步A1234为3/32、B42为1/32、B1234为2/32；B2025第一步6/32，随后恢复。C本次目标没有局部错误传播，但可以大幅切换合法Parent。父链在注入时已被上游错误破坏，应与模型更新造成的新局部错误分开。

自然child污染后C1234一步恢复9.375%、两步78.125%、八步100%；C2025一步就达100%。所以自然四轮语义表现更好，不代表所有污染下恢复更快。

### 10.4 路径消融与activation patch

|操作|具体干预|关键限制|
|---|---|---|
|static_off|屏蔽后续source、degree、邻接聚合、edge bias的adj分量|改变运行分布；hidden可能仍缓存图|
|parent_read_off|去掉P@base通道|不是去掉所有parent路径|
|hidden_off|去掉C的hidden_input贡献|A/B是不活跃通道负对照|
|patch_read|第一步替换同步clean的Parent读取激活|clean donor与dirty背景可能不一致|
|patch_z|第一步替换child encoder输出|同时影响q/k、readout及后续hidden|
|hidden_noise/patch|两节点RMS×0.1噪声，第二步前恢复clean hidden|弱噪声支持有限，不能代表所有连续污染|

**C1234：**parent读取或hidden反馈消融后，clean目标仍100%有效，dirty恢复从100%降为0%。这支持这些通道对该条件下恢复有因果贡献，不能进一步声称它们专门实现错误检测。

**C2025：**hidden消融没有同样损伤；不能把C1234解释推广到全部C模型。C42的parent读取消融连clean也损坏，不能称为纠错专用通道。

**B1234：**patch_read第一步提高dirty恢复31.25个百分点，八步仍提高12.50；但其他模型的patch可能降低表现。C1234的read/z patch第二步均下降53.125个百分点，后来恢复。这些反例需要与成功结果同时报告。

### 10.5 原输入与Restart

static_off使大部分受损目标无法恢复，且部分clean状态/全图也失败。这与恢复依赖持续输入相容，但不能单凭分布外删除输入就证明从头重算。Restart分别给予相同剩余8步、相同累计12步预算；相同或不同终点都不足以证明内部机制相同或不同。

### 10.6 能说到哪一步

已支持：某些非法状态能在后续递归恢复；某些路径改变会影响恢复；影响依赖seed、起点和干预方式。

尚未支持：模型显式检测错误并决定修复；恢复独立于原图重算；纠错训练单独造成全部提升；连续表示本身必然优于离散表示。

![Phase6目标恢复和保持曲线](C:/Users/lenovo/Documents/pku-self-correction/reports/bfs_phase6/recovery_retention_curves.png)










