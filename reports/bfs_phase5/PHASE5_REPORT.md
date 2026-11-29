# BFS Phase 5：Exact 与 Semantic 统一重新评测

2026-11-23。九个冻结epoch100最终checkpoint × 三个固定测试规模 × 4/12轮，共54条正式结果。新推理采用已有生产模型，只读加载权重与测试集；未训练、未修改标签或生产代码、未覆盖Phase1～4。机制干预未执行。

## 1. 协议审计与回归验证

Checkpoint位于 `new/runs/bfs_paper_aligned_v1/{A,B,C}_seed{42,1234,2025}/last.pt`。逐个核对checkpoint内config与run/config.json相等、组与seed相符、epoch=100、架构一致，并strict加载全部参数；九模型均为156300更新。A/C为2层hidden256、16头；B为4层hidden384、16头。全部使用last模型，没有Test挑选。

原测试文件为 `new/runs/bfs_paper_aligned_data/test_n{32,64,128}.pt`，每规模1024张，数据seed910003；n128原文件直接复用，未重新采样。数据、checkpoint及相关源文件SHA256、实际配置、运行环境见manifest.json；推理后再次核验数据与权重hash不变。

Loop0为initial，Loop1表示执行一次step之后。新推理用eval/no_grad、float32、matmul_precision=medium、batch16；parent按logits.argmax，reach按logits>0解码，与原counts/row完全一致。无节点padding，所有节点参与Exact。输出直接对照最终out/final_reach，不把中间hint当最终标签。

**324项“模型×规模×Loop1～12”的历史Exact回归全部通过**：每项核对原curve中的parent、parent整图、reach、joint整图及图数量。n128九模型全部12轮解码输出还与deep_v3逐元素相等。Exact Joint Node为按原parent/reach正确性取交集新汇出的统计；原历史curve未存该项，不能声称对它完成历史数值回归。

原主指标使用数据深度预算，n32为5轮，n64/n128为4轮。因此n32本次4轮严格对照历史curve第4轮，而不是把历史5轮结果重命名；同样逐项检查历史第5轮。该差异来自预算协议，不通过修改指标强求一致。此次按用户要求统一4轮为主、12轮为诊断。

## 2. 原图、独立BFS与数学定义

CLRS BfsSampler调用无向Erdős–Rényi采样器，默认p=0.5，随机source；三个真实测试集adj均核对为对称。官方算法按A[u,v]解释u→v。本验证器仍按有向边规则写成队列BFS，使用原adj与source独立计算距离d，不读模型parent。adj的自环不会改变距离。保存的CLRS源码见CLRS_SOURCE.txt。

官方初始pi[v]=v、仅源点reach=1；源点与不可达节点保留self pointer。每规模独立BFS可达性均与最终Reach标签逐节点一致，所有CLRS parent标签均通过语义验证。实际三个测试集不可达节点数见下面数据表；无样本的分层准确率为NA而非100%。

设P为预测parent，R为预测reach，Y/Q为原标签，M={v:d(v)>0}。对M中的节点，L(v)=1当且仅当P合法、有边P(v)→v、d(P(v))≥0且d(P(v))+1=d(v)；源点及不可达点L(v)=1当且仅当P(v)=v。

- Exact Parent = mean[P=Y]，分母全部节点。
- Exact Reach = mean[R=Q]；Exact Joint Node = mean[(P=Y)∧(R=Q)]。
- Exact FS = mean_graph[所有节点(P=Y)∧(R=Q)]。
- Semantic Parent / Reachable Non-source Parent Validity = sum_M L / |M|，分母仅可达非源节点。两列是有意保留的同义指标。
- Source Convention、Unreachable Convention分别在对应节点集合计算L；空分母NA。
- Semantic Reach = mean[R=(d≥0)]，来源为独立BFS；本数据与Exact Reach数值相同，但独立核验。
- Semantic Joint Node = mean[L∧(R=(d≥0))]，分母全部节点。
- Semantic FS = mean_graph[所有节点L∧(R=(d≥0))]，直接逐图判断，不从平均准确率推算。

每条parent边严格降距，且源点self，因此完整图满足L时所有可达parent链必然到源点。本次也显式追踪预测链并断言整图结果一致。**局部节点合法与上游链整体合法不同**：Phase3的节点有效性还检查上游链；本次按用户指定报告局部Semantic Joint，同时增加chain_valid_joint_node和两种转移口径供比较。两阶段Semantic FS口径一致，不更改原指标。

所有CSV中的准确率以0～100百分数存储，delta与样本SD单位是百分点；计数列为整数。CSV使用NA表示缺失，不能视为0。每组均值是三个seed结果的算术均值，样本SD=√[Σ(x−均值)²/(3−1)]，没有把3072张图混成一个seed。误差棒是seed SD，不是置信区间，显示范围可以超过概率边界。

## 3. 三规模结果：三个Seed均值与样本标准差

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

|规模|图数|不可达节点数|历史主预算|本次主预算|
|---|---:|---:|---:|---:|
|32|1024|3|5|4|
|64|1024|0|4|4|
|128|1024|0|4|4|

## 4. n128九模型单Seed结果

|模型|Seed|Exact FS@4|Semantic FS@4|Exact FS@12|Semantic FS@12|
|---|---:|---:|---:|---:|---:|
|A|42|0.0000|0.0000|0.0000|0.0000|
|A|1234|0.0000|0.0000|0.0000|0.0000|
|A|2025|0.0000|0.0000|0.0000|0.0000|
|B|42|0.0000|69.6289|0.0000|69.9219|
|B|1234|0.0000|39.2578|0.0000|39.2578|
|B|2025|0.0000|0.2930|0.0000|2.5391|
|C|42|0.6836|32.8125|3.0273|65.7227|
|C|1234|16.5039|100.0000|16.9922|98.3398|
|C|2025|0.8789|16.3086|23.5352|90.3320|

## 5. 标签一致性与算法语义的差距

正式4轮中差距最大的六个模型/规模（Semantic FS − Exact FS，百分点）：

- C seed1234 n128：83.4961；Exact=16.5039%，Semantic=100.0000%。
- B seed42 n128：69.6289；Exact=0.0000%，Semantic=69.6289%。
- C seed1234 n64：40.5273；Exact=59.4727%，Semantic=100.0000%。
- B seed1234 n128：39.2578；Exact=0.0000%，Semantic=39.2578%。
- B seed1234 n64：33.7891；Exact=65.7227%，Semantic=99.5117%。
- C seed42 n128：32.1289；Exact=0.6836%，Semantic=32.8125%。

Semantic成功而Exact失败的图，Reach正确、完整parent树也合法，失败仅来自CLRS的确定性选择；这个差值可描述此类图的占比。但Semantic失败的图存在真实parent或reach错误，不能一律称为合法替代。逐模型的mismatch、合法替代、无效parent数量见PARENT_VALIDITY_REPORT.md。

### C seed1234复现

独立重推理确认第4轮Semantic FS=100%，Exact FS=16.50390625%，3,529个Parent mismatch全部为合法最短路径替代parent。没有将Exact改为100%。第12轮Semantic FS=98.33984375%，Exact FS=16.9921875%；额外循环可能增加canonical匹配却降低语义正确性。

### C seed2025恢复

第4→12轮Semantic FS：16.30859375% → 90.33203125%。按全部131072节点的parent语义与Reach联合有效性，端点转移如下：

|转移|节点数|
|---|---:|
|invalid_to_valid|3210|
|valid_to_invalid|0|
|invalid_to_invalid|407|
|valid_to_valid|127455|

Invalid→Valid为3,210，与Phase3一致，不是仅仅合法parent之间切换；这一变化支持“非法输出减少”。这里是4/12端点比较，不是把8次相邻转移相加，不能排除中途变化；也不证明模型识别并修复内部错误。

## 6. A/B/C排序是否改变

- n64，4轮exact_fs：A=79.9479%；B=72.5586%；C=53.2552%。
- n64，4轮semantic_fs：B=99.7396%；A=86.0677%；C=72.9492%。
- n128，4轮exact_fs：C=6.0221%；A=0.0000%；B=0.0000%。
- n128，4轮semantic_fs：C=49.7070%；B=36.3932%；A=0.0000%。

以上按实际均值列顺序，数值相同视为并列，不作显著性推断。**n64排名确实改变：Exact为A>B>C，Semantic为B>A>C。**B的语义整图均值99.7396%，样本SD仅0.2458个百分点，说明此规模下三个seed的大量Exact失败主要来自确定性择父差异。A仍有语义错误，C则存在很大的seed差异。

**n128按组均值，C在两种体系下都最高；但Semantic下B也有36.3932%的完整合法图，而A仍为0%。**因此原“C优于A/B”的均值方向保留，但不能据此断言C每个seed都优于B，也不能把B的Exact FS=0解释为没有BFS能力。训练容量与反馈方式存在混杂，不能由组均值直接识别污染训练的因果作用。

额外预算也有负面结果：C在n32的Semantic FS组均值从四轮100%降为十二轮96.2891%，Exact从100%降为96.0938%；因此n128的额外循环增益不能推广成“循环越多越好”。

## 7. 结论：是否学会BFS，是否证明Self-Correction

不能用一个“学会/没学会”概括九个模型。当前固定分布上，部分模型确实能输出合法BFS，但未严格复现CLRS择父规则；C1234 n128四轮是明确例子。其他模型仍有真实语义错误；A在n128的失败不能仅用标签不一致解释。n32/n64/n128与各seed必须分别报告。

合法parent替换、非法状态恢复和正确状态退化均需区分。C2025非法状态减少、C1234额外循环后语义退化，是输出层面的观察。没有受控阻断原输入、没有匹配重启对照，也没有内部表示因果干预，因此不能证明提升来自“内部状态修复”，更不能排除持续重新计算。

本次结果限于原无向、p=0.5图分布与三个seed；它不证明一般稀疏图、任意深度、不可达场景或所有更大图上的算法掌握。语义指标补充Exact，不能替代Exact，也不能用12轮替换正式4轮。

下一步可按Phase3方案开展配对clean/corrupt、原输入注入消融和restart干预；A-large/B同容量、D/C同容量训练对照用于隔离机制。此处仅建议，不启动。现有缺失的训练loss分项、validation loss、梯度、历史最佳权重仍缺失，不补造、不根据本Test选权重。

## 8. 文件与验证

- EXACT_RESULTS.csv、SEMANTIC_RESULTS.csv：54条独立指标。
- NINE_MODELS_COMPARISON.csv：54条统一比较，所有分层分母与错误计数。
- SEED_MEAN_STD.csv：组/规模/循环/指标的均值与样本SD。
- LOOP_COMPARISON.csv：27条4→12对比与节点端点转移。
- PARENT_VALIDITY_REPORT.md：全部模型parent合法性诊断。
- exact_vs_semantic_fs.png、exact_vs_semantic_parent_accuracy.png：组均值±seed SD；Parent两指标分母不同已在图题明确。
- nine_models_n128_comparison.png、four_vs_twelve_loops.png、seed_variance_comparison.png：单seed、计算预算与跨seed变异。
- raw/：本次27份全12轮新推理输出；results.json、transitions.json、regression.json、manifest.json用于复核。

合成反例测试覆盖有向边方向、合法替代父节点、非法距离、越界、源点/不可达约定、Reach错误、父节点环及局部/链语义区别。验证通过；旧模型与测试文件推理前后SHA256一致。
