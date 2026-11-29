import csv,json
from pathlib import Path
import numpy as np
P=Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/new/reports/bfs_phase6')
def load(name):return list(csv.DictReader((P/name).open(encoding='utf-8-sig')))
s=load('STATE_INTERVENTION_RESULTS.csv');a=load('INPUT_ABLATION_RESULTS.csv');c=load('CAUSAL_PATHWAY_RESULTS.csv');r=load('RECOVERY_RETENTION_RESULTS.csv');pc=load('PARENT_CHILD_ANALYSIS.csv');restart=load('RESTART_CONTROL_RESULTS.csv');conf=load('CONFIDENCE_DYNAMICS.csv')
def find(data,g,seed,n,cond,k):return next(x for x in data if (x['model'],x['seed'],x['scale'],x['condition'],x['step'])==(g,str(seed),str(n),cond,str(k)))
fmt=lambda x:f'{float(x):.2f}'
text='''# BFS Phase 6：Read–Compute–Write 机制干预报告

2026-11-23。**本阶段已执行冻结模型干预，不是仅设计方案。**九个既有模型、n32/n64/n128共27个模型×规模，21种条件，111168条graph-step追踪。没有重新训练、改变标签、修改生产代码、覆盖checkpoint或此前阶段结果。原模型源文件、权重、测试数据的SHA256在运行后保持一致。

## 1. 问题、样本与证据等级

本阶段研究“面对正确/错误/未完成状态，下一轮如何更新”，而非重新估计Phase5的总体测试准确率。n128选择原测试集中最早32张存在深度≥2节点的图；n32/n64各16张。每图取最小编号的深度≥2节点v，u=canonical_parent(v)，保证u不是source。同规模九模型使用相同ID、u、v。选择不依赖模型输出，但不是随机总体抽样，偏向特定节点编号和深度，不能外推到所有节点、图类型或任意污染。每个n128单seed的3.125个百分点只对应1张图。

模型都从initial运行4轮，注入后观察8次更新。step0是注入后，step1/8分别是总Loop5/12。C1234和C2025为Phase5结果驱动的探索性案例；本报告没有根据干预结果挑选权重。所有三seed、三个规模结果保留，主文突出n128。具体图ID见manifest.json，事前方案见PROTOCOL.md。

独立wrapper逐张量核对前4轮生产step输出；natural clean第12轮逐节点核对Phase5输出；clean identity patch逐张量保持相同。27个组合均通过。attention通过模块forward hook读取，未重写Transformer。原生产文件未修改。

## 2. 什么是Read、Compute和Write

模型每轮都计算 `base -> graph aggregation / p@base -> Transformer -> pointer/reach heads`，C额外读取上一轮hidden。**没有显式“是否重算/是否写入”的学习门：每轮无条件写回新的p/r，C写回z。**因此“父节点未变”只表示输出内容保留，不能解释为跳过计算。

- Read代理：当前parent分布在u上的质量、p@base激活、target到u的各层各头平均注意力、hidden反馈幅度。
- Compute代理：candidate parent/reach、候选语义合法性、最大parent概率、top1−top2 logit margin、entropy。
- Write代理：parent/reach解码是否改变、p分布L1变化、目标语义/精确状态变化。Parent不变但概率改变仍属于张量更新。
- 每个模型/规模每种条件前4张图还保存了逐轮target的parent-read、z、hidden实际向量（NPZ）；全部图保存标量。不是保存了全网络全部神经元。

注意力只是read路径的关联代理，不能证明模型使用了某个事实；置信度不是内部错误检测器。因果结论来自受控路径替换/消融的配对差，而非注意力或置信度本身。

## 3. 状态干预与Exact/Semantic口径

四种paired状态在同一个自然第4轮背景上，仅控制u/v字段：A=上游正确、child正确；B=上游错误、child正确；C=上游正确、child错误；D=都错误。正确parent使用标签对应的合法节点，错误parent使用self（u/v深度>0，确定非法）；Parent行用one-hot，Reach统一1。Pending使child=self、Reach=0。保持原hidden。另有natural_clean与仅改自然child的natural_bad_child，不把人工字段覆盖误称为自然状态。

正确性评价允许合法非canonical parent，绝不将它归为错误。paired正确状态使用canonical只为保证起点可控，不改变评价定义。对连续C，one-hot注入改变分布熵，字段与保留hidden可能不一致；这限制跨组因果解释。

对上游u施加错误，并不自动使child自己的边/距离非法；但其预测链可能已断。因此同时报告：child局部parent+reach合法、完整parent链合法、Exact节点、Exact FS、Semantic FS、非法parent/reach/链计数。原始图上独立队列BFS计算距离，不使用预测parent作oracle，沿用Phase5定义。`child_parent_chain_valid`和`invalid_parent_chain_count`独立于Reach；`child_chain_valid`还要求Reach正确。兼容字段`invalid_chain_count`只计局部parent/reach正确但上游链无效的节点，不是全部非法链总数。

`actual_parent_fields_changed`与`actual_parent_change_rate`记录相对自然起点的反馈行张量变化，不等于argmax错误率；r/h变化分别单列。自然与干预child的有效性也保留，可区分强制改动与真正造成的新错误。干预只覆盖代码明确的u/v字段，其余p/r/h背景保留；路径消融则有独立条件名。

Recovery=初始无效child在当前步变合法数/初始无效数；Semantic Retention=初始有效child当前仍合法数/初始有效数；Regression为同分母下当前无效比例。Decoded State Retention另要求parent和reach仍与注入时相同。空分母NA。Recovery Times区分首次恢复与之后直至观察终点保持正确；未恢复为右删失，不填成8步。跨轮转移是事件数，不能当作独立图数。

## 4. n128：恢复、保持与上游错误传播

下表为注入后8次更新的child局部语义正确率（%），每格32张图。paired_A/B起点child局部正确，paired_C/D起点child错误。它是目标节点指标，**不是整图FS**。

|模型|Seed|paired A|paired B|paired C|paired D|Pending|natural clean整图Semantic FS|
|---|---:|---:|---:|---:|---:|---:|---:|
'''
for g in 'ABC':
 for seed in [42,1234,2025]:
  vals=[find(s,g,seed,128,cond,8)['child_local_valid_pct'] for cond in ['paired_A','paired_B','paired_C','paired_D','paired_pending']]
  fs=find(s,g,seed,128,'natural_clean',8)['semantic_fs_pct']
  text+='|'+ '|'.join([g,str(seed)]+[fmt(v) for v in vals]+[fmt(fs)])+'|\n'
text+='''
重要反例：A42自然n128整图完全失败，但手动设置两个局部正确节点后，错误child在一些图上可以恢复。这是局部信息和干预起点的能力，不代表A42已经具备完整BFS求解能力。

**上游错误确实可能损害原本正确的child。**相对同图paired_A，paired_B在第8次更新产生额外局部错误：A1234为3/32，B42为1/32，B1234为2/32。B2025第一步为6/32，随后恢复；C三seed在这32张图上没有出现该局部错误传播。但C可切换合法parent：paired_B第一步child parent变化率C42/1234/2025分别为93.75%、59.375%、100%，局部语义仍全部正确。故“改了parent”不等于“算错了”。

注入时paired_B的child局部正确、完整parent链均无效；这不是模型新产生的错误。C1234第一步链有效率78.125%，第二步100%；反映上游链修复需要时间。必须将注入即造成的链断裂与随后模型更新引起的局部损伤分开。

### 两个C案例：自然解题好，不一定恢复更快

|模型|条件|追加1步child有效率|追加2步|追加8步|
|---|---|---:|---:|---:|
'''
for seed in [1234,2025]:
 for cond in ['natural_bad_child','paired_D','paired_pending']:
  text+=f'|C{seed}|{cond}|'+ '|'.join(fmt(find(s,'C',seed,128,cond,k)['child_local_valid_pct']) for k in [1,2,8])+'|\n'
text+='''
C1234原始四轮语义表现好，但强制“已完成却错误”的child恢复慢于Pending；这说明状态编码影响后续更新。C2025这批目标的一步恢复更快。两者并不能推导出谁总体机制更优，因为只考察一种污染、一个注入时刻和固定小样本。

## 5. 原输入、Parent读取与Hidden路径

static_off从下一步起屏蔽显式source、degree、邻接聚合和edge_bias的adj分量；保留位置、eye、当前parent对角项、p@base、Reach与hidden。oracle仍为原图。parent_read_off仅屏蔽p@base，**没有屏蔽所有parent路径**；hidden_off仅去掉C的hidden_input项。均执行clean A与dirty D配对，不能只看dirty结果。

下表为n128追加8步child有效率，括号为clean/dirty；“正常”对应paired_A/paired_D。

|模型|Seed|正常|static off|parent read off|hidden off|
|---|---:|---:|---:|---:|---:|
'''
for g in 'ABC':
 for seed in [42,1234,2025]:
  vals=[]
  for mode in ['normal','static_off','parent_read_off','hidden_off']:
   clean='paired_A' if mode=='normal' else mode+'_clean';dirty='paired_D' if mode=='normal' else mode+'_dirty'
   vals.append(fmt(find(s,g,seed,128,clean,8)['child_local_valid_pct'])+' / '+fmt(find(s,g,seed,128,dirty,8)['child_local_valid_pct']))
  text+='|'+ '|'.join([g,str(seed)]+vals)+'|\n'
text+='''
**C1234是最清楚的路径分离案例：**去掉p@base或hidden反馈，clean child仍100%有效，但dirty child恢复从100%降为0%。在当前干预设置内，这提供两条路径对恢复行为有因果作用的证据，而不是“单纯把整个模型弄坏”的同义描述。仍不证明这些路径专门检测错误；它们也可能承载从头再求解所需的信息。

C42的parent-read消融同时严重损伤clean与dirty，不能归为纠错专用路径。C2025的hidden消融没有降低目标恢复，甚至改变了全图表现；不能把C1234的hidden依赖推广到全部连续模型。A/B的hidden消融和噪声是无活跃反馈通道的负对照，结果按预期不改变自然parent。

static_off几乎使所有dirty目标无法恢复；但有些clean目标仍保持正确，而全图已失败。这支持持续输入注入参与当前运行的恢复，却**不能单凭分布外消融证明模型必然从头重算**。初始hidden/状态可能缓存图，反之完整屏蔽后模型也可能因运行分布变化而失效。

## 6. 激活恢复与hidden patch：有效与无效结果都报告

候选路径由forward结构确定：parent读取p@base、局部encoder输出z、跨轮hidden。第5轮一次性替换parent-read激活或child z为同步clean A donor；clean自身替换为严格identity对照。z替换会影响目标q/k、readout及C下一轮hidden，不能称作只操纵write门。

- B1234：parent-read clean patch在第一步提高dirty child有效率31.25个百分点，第8步仍提高12.50；z patch第一步提高12.50，第8步提高9.375。clean替换效应0。这支持可恢复的损伤通过这些激活路径传播。
- patch并非普遍修复。A1234的z patch第8步反而降低34.375个百分点；C1234的read/z patch在第2步均降低53.125个百分点，最终仍恢复。来自clean donor的局部激活与dirty背景可能不一致，因此不能把失败归为“路径不重要”，也不能只报告成功patch。
- hidden_noise只在u/v hidden使用RMS×0.1 Gaussian；hidden_patch在经历一次受损计算后，于第二次更新前恢复u/v的同步natural clean hidden，其他字段不恢复。此次弱噪声和两节点支持下，目标有效性未显示稳定的额外恢复增益（逐步完整差值见CAUSAL_PATHWAY_RESULTS）。这不是噪声恢复机制成立的证据，也不能证明hidden不重要；hidden消融与小幅噪声属于不同干预。

置信度、margin、entropy、attention均保留逐轮记录，不用其高低推断模型内部存在错误检测器。C的clean目标可以argmax不变但概率和hidden继续更新，体现解码保持不等于停止计算。

## 7. Restart对照

从原initial重启，不保留受损p/r/h。分别比较8次相同剩余更新预算，以及12次相同总更新预算；两者独立命名。对于原模型可自然完成的图，restart也可能恢复；对于A的n128总体失败，restart不解决规模泛化。

|模型|Seed|自然child污染后+8步有效率|restart8步|污染后整图Semantic FS|restart8步整图Semantic FS|
|---|---:|---:|---:|---:|---:|
'''
for g in 'ABC':
 for seed in [42,1234,2025]:
  q=next(x for x in restart if (x['model'],x['seed'],x['scale'],x['step'],x['corruption'],x['budget'])==(g,str(seed),'128','8','natural_bad_child','same_remaining_updates'))
  text+='|'+ '|'.join([g,str(seed)]+[fmt(q[k]) for k in ['left_child_valid_pct','right_child_valid_pct','left_semantic_fs_pct','right_semantic_fs_pct']])+'|\n'
text+='''
恢复与restart终点相似不等于内部执行相同；不同也不自动意味着错误检测。当前配对实验证明某些状态和路径对输出有作用，但没有证明模型在内部明确选择“重算还是保留”。

## 8. 六个研究问题的回答

1. **纠错训练是否改变重算倾向？** 当前不能作训练因果结论。A/B容量不同，C的连续反馈、hidden和训练轨迹也不同；没有同容量A-large/B与同训练路径D/C对照。架构层面所有组每轮都重新计算，能比较的是输出保持、状态恢复、路径依赖。
2. **是否保留正确中间结果？** 在本次终态附近人工paired_A起点，n128追加8步目标局部语义均保持/恢复至100%；但某些模型中途退化，不能由终点断言逐步始终保留。更不能推广为所有自然中间状态；本次只注入于Loop4，Pending也是人为构造。
3. **上游错误是否损害下游？** 是，在A1234、B的部分seed有配对局部损伤；C本样本主要是合法parent切换与链恢复。发生频率、早期与终点差异已分别记录。
4. **能否不反复读原输入而恢复？** 不能证明。static_off多数恢复失败，并有clean损伤；但它是分布外干预，hidden也可缓存原输入。现有证据不足以认定恢复完全由内部状态独立支持或必然从头重算。
5. **哪些路径有因果贡献？** p@base及部分模型的hidden反馈参与恢复；C1234的clean/dirty分离、B1234的activation rescue是具体证据。作用强度与方向依seed而异，z/读取patch也可能造成新不一致。
6. **离散与连续有什么差异？** C的概率/hidden可持续变化而解码不变；C三seed在本次父子字段损坏后最终目标恢复均100%，但速度和hidden依赖不同。A/B有离散保持和不完全恢复。由于容量/训练策略和干预one-hot分布变化混杂，不能因果归为离散/连续本身。

**可支持的结论是：存在可重复的行为恢复，并识别了条件性的路径依赖。尚不足以证明独立于重新计算的内部错误检测—修复机制，不能宣称已证明真正Self-Correction。**

## 9. 限制与下一步

样本小、非随机、节点选择固定，只用一个污染时刻与self-pointer错误；不覆盖所有合法错误类型、长链/稀疏图或所有噪声强度。人工字段覆盖可能注入教师信息；step0的链断裂是直接干预后果。必须保留natural对照与完整Exact/语义指标，不能将探索样本结果替代Phase5。

下一步预注册随机图/节点、不同注入轮、多个非法parent与合法替代对照；增加同容量A-large/B和D/C来隔离训练作用；对C1234进一步拆分hidden和parent读取，并设计干净的路径级donor替换与不同位置控制。先确认反例和配对效果再扩大。本阶段不启动新训练。

## 10. 交付与字段单位

要求的8个CSV和4张图均已生成；另有CAUSAL_PATHWAY_RESULTS.csv、RECOVERY_TIMES.csv、manifest.json、PROTOCOL.md以及raw_v2下各模型追踪/activation/checks/完整解码预测。READ_COMPUTE_WRITE_TRACE中0/1为事件标记、accuracy/probability为0～1；聚合文件`_pct`为百分数，`_pp`为百分点。NA表示空分母或step0没有candidate，不代表0。

为独立核验链/Reach，第二次推理补存了全部图、全部条件每步的完整parent/reach；初次所有标量逐项精确复现，首轮raw也保留。最终汇总只来自raw_v2，没有将两轮重复样本合并。VALIDATION.json记录从保存预测独立重算Exact/Semantic/链指标与父子修改范围的核验结果。

state_transition_matrix图是paired_D相邻轮事件累计（每模型32图×8=256事件），不是端点恢复图数；recovery_retention_curves为目标局部正确率。attention图为跨层/头均值代理，会掩盖专门头；原hidden缺失训练日志仍缺失，本阶段没有补造loss、gradient或历史权重。
'''
(P/'PHASE6_REPORT.md').write_text(text,encoding='utf8')
print('REPORT WRITTEN')
