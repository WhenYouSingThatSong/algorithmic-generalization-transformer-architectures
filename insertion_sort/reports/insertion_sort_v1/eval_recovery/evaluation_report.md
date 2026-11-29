# Insertion Sort A_seed42：已有权重评测恢复

本次只加载已有checkpoint进行推理，没有训练、optimizer.step、反向传播或修改参数。原训练脚本、原日志、原checkpoint均保留。主结果为原自由递归协议加必要的位置域修复；教师强制和反馈调整是独立诊断，不替代主结果。

## 1. 原错误与最小修复

原脚本：`/nfs-data/sdd/cuiyuehan/loop_self_correction/new/experiments/train_insertion.py`。

`key[B,n]`是原数组的元素值；`i/j[B,n]`应是CLRS控制位置的one-hot或概率标记。模型的`i_head/j_head`却固定为`Linear(256,128)`，沿节点维mean后输出`[B,128]`。原`encode`对全部128类别softmax/argmax，反馈的i/j因此也为`[B,128]`。

原step里的`if p.shape[1] != n`不能触发保护：parent已经是`[B,n,n]`，其第1维等于n，但i/j不等于n。第二轮在stack(key,pos,i,j,...)时失败。不是hidden256和输入32的冲突，也不是checkpoint加载失败。

修复仅在新评测脚本的`fixed_encode`中规定控制头的合法输出域为`0..n-1`，在softmax之前排除不存在的索引。参数仍为128类，未修改权重、头结构或forward网络。原parent head也已经使用`[..., :n]`这一索引域约束。

|张量|原始|修复后|
|---|---|---|
|key/pos|[16,32]|[16,32]|
|原始i/j logits|[16,128]|[16,128]，权重不变|
|合法位置logits|未定义|[16,32]，仅允许输入中的真实位置|
|反馈i/j|[16,128]|[16,32]|
|parent|[16,32,32]|不变|
|hidden|[16,32,256]|不变|

这不是reshape或为凑维度裁剪错误状态；修复的是控制变量的类别域。对本次A组argmax解码，所选位置只会在原来选中不存在位置时改变；合法域限制也修正了反馈张量长度。原始越界argmax次数在JSON中记录。n128域不变，无需屏蔽任何类别。

## 2. 权重与结构核查

- checkpoint：`runs/insertion_sort_v1/A_seed42/last.pt`。
- 内容仅有`model/group/seed`，元信息为A/42；没有epoch、optimizer、RNG或完整模型配置。
- `load_state_dict(strict=True)`成功，加载后逐张量与checkpoint核对相等；推理后模型state_dict哈希不变。
- hidden256、2层由权重形状确认；16头由实际队列命令与原默认配置确认，head数本身不能仅凭state_dict唯一推出。
- 原配置为 **NoPE**，不是BFS aligned的DeBERTa；此处忠实恢复已有模型，不换架构。
- 源码在100 epoch循环后才save；日志按每10轮打印，最后打印91。checkpoint没有epoch字段，不能单凭checkpoint独立证明轮次。没有伪造epoch元数据。
- 文件前后SHA256均为：`b467f5b7f580dea9533281831ce992d8f159163a245dc4e5ed37c0f9e3307468`。

## 3. 数据、预算与指标

沿用原评测：官方CLRS insertion_sort，seed910003，每个n=32/64/128调用原dataset取得1024条测试记录，batch16；每样本n个hint，主预算为n−1次转移，即31/63/127。另记录Loop0以及额外8轮诊断，额外轮不用于择优。

CLRS `pred`是按原始元素身份索引的前驱指针，不是排序后的数组，也不是位置排列。完整解码要求：唯一self根、其它节点各有一个前驱、每个节点最多一个后继、从根遍历恰好覆盖全部节点。非法链不经排序、匹配或其他求解器修复。

设序列g的预测前驱为p_gv，最终目标为p*_gv，解码的顺序为o_g，稳定排序目标为o*_g，输入为x_g。L_g表示预测链合法。

- Pointer Accuracy = Σ1[p=p*]/(G·n)。这是前驱字段准确率，**不是元素位置准确率**。
- Element Accuracy = Σ L_g·1[x_g[o_g[k]]=sort(x_g)[k]]/(G·n)。非法链作为解码失败，其所有位置不计正确；合法链条件下的元素准确率在没有合法链时为NA。
- Exact Sequence Accuracy = mean(L_g AND o_g=o*_g)，检查稳定身份顺序，不因重复值放宽。
- Sorting Success Rate = mean(L_g AND 解码值非递减)。合法链保证输入元素不丢不重。
- Intermediate Pointer Accuracy(t)与第min(t,n−1)个真实hint比较。未完成状态不以终态作为中间状态正确性目标。
- 图中另外给出“相对最终目标的pointer准确率”观察进展，明确不是每轮算法状态正确性。

原dataset有放回抽样，1024条并非1024个独立样本：n32/64/128分别只有658/654/652个唯一输入。本次不修改数据划分或换成更有利的数据。保存了全部实际测试输入与预测轨迹，可复查重复样本。

按现有源码的训练seed710045与SortingSampler的RandomState uniform逻辑重建50000个候选训练输入；检查n32测试与候选集完整数组的float32精确重合数为0。以小规模真实CLRS采样交叉验证重建逻辑。n64/128与训练长度不同。原训练数据缓存与历史来源hash未保存，故“无重合”是依据当前训练源码与seed重建的检查，不能提供已丢失历史缓存的密码学证明。

## 4. 主评测结果

|输入长度|主循环数|前驱Pointer Accuracy|Element Accuracy（非法链计失败）|Exact Sequence|Sorting Success|合法链比例|
|---|---:|---:|---:|---:|---:|---:|
|32|31|4.0924%|0%|0%|0%|0%|
|64|63|1.4206%|0%|0%|0%|0%|
|128|127|0.7927%|0%|0%|0%|0%|

三种长度均没有一条合法完整链，不能通过pointer百分比宣称已学会排序。条件于合法链的元素准确率为NA。额外8轮后pointer分别为4.2450%、1.3947%、0.8003%，排序成功率仍为0。

## 5. 逐轮结果

完整每一轮数据在`loop_accuracy.csv`：n32为0–39轮，n64为0–71轮，n128为0–135轮。主预算以虚线标记在`accuracy_vs_loop.png`。

|n|Loop|相对最终目标Pointer %|相对当前hint Pointer %|
|---|---:|---:|---:|
|32|0|3.1250|3.1250|
|32|1|3.2745|14.7400|
|32|2|3.3356|20.4315|
|32|3|3.4332|19.4519|
|32|31|4.0924|4.0924|
|64|0|1.5625|1.5625|
|64|1|1.6739|2.1851|
|64|2|1.4572|2.3361|
|64|3|1.6449|2.2598|
|64|63|1.4206|1.4206|
|128|0|0.7813|0.7813|
|128|1|0.7599|1.1711|
|128|2|0.7912|1.0765|
|128|3|0.8034|1.1131|
|128|127|0.7927|0.7927|

Loop0很低的原因是主协议保留原`initial()`：它返回identity pointer `[0,1,2,...]`，而CLRS初态应为`[0,0,1,2,...]`。该错误并不由维度修复自动消除；独立对照见下节。尚未完成排序不能算算法错误，但这里初态本身就不符合对应hint。

## 6. 同权重的反馈诊断（n32，单独报告）

|协议|Pointer准确率|完整前驱完全正确|解释|
|---|---:|---:|---|
|正确教师状态逐步输入|98.4786%|72.3664%|统计31744个单步状态，**不是最终排序成功率**|
|只改为CLRS正确初态，继续原hidden反馈|7.0160%|0%|最后31轮结果|
|CLRS正确初态，且每轮hidden清零|19.5862%|0%|最后31轮结果；不替代主评测|

发现的训练/评测差异：

1. A训练每一步调用teacher_state，使用CLRS前驱初态，评测从identity开始。
2. A训练hidden每步为零，但评测把z跨轮送入hidden_in。hidden_in在训练中没有接收到非零hidden的任务学习信号；不能期待这条推理反馈路径已学好。
3. 训练teacher forcing使模型总能得到正确状态；修复初态和hidden后仍自由递归失败，说明不能把所有问题仅归于shape bug。
4. pred_head固定128行，训练n32时仅前32行参与pointer输出，后96类没有在该头上接受任务监督。i/j虽在128类CE内，但32以上类别从未作为正确目标。这是n64/128外推的额外限制，不允许用改变模型头来绕过。

结论：checkpoint可以正常加载，具有一定单步能力；已有自由递归系统没有可靠排序能力。无需重训就能恢复和诊断评测，但这**不等于**无需进一步方法改进就能获得高准确率。

## 7. 错误变化、自纠错与稳定性

`error_recovery.csv`严格以最终前驱目标定义q_t(v)=1[p_t(v)=p*(v)]，记录WC/CW/WW：

- Error Recovery Rate(t)=#(q_{t−1}=0,q_t=1)/#(q_{t−1}=0)。
- Error Propagation Rate(t)=#(q_{t−1}=1,q_t=0)/#(q_{t−1}=1)。这里只是正确变错比例，不能证明节点间因果传播。
- State Stability(t)=mean((p_t,i_t,j_t)=(p_{t−1},i_{t−1},j_{t−1}))，是解码语义状态稳定，不是hidden向量收敛。
- Oscillation Rate(t)=mean(p_t=p_{t−2} AND p_t≠p_{t−1})，仅指前驱的两轮重复。

|n|主预算最后一步WC率|CW率|语义状态单步不变比例|
|---|---:|---:|---:|
|32|0.2036%|4.7726%|47.2656%|
|64|0.7709%|53.8871%|7.6172%|
|128|0.0623%|6.2622%|18.3594%|

可见局部前驱错误有变正确，也存在正确变错和振荡；最终整序列仍全部失败，因此不能称为有效的排序自纠错。`stable_wrong`只表示前驱相邻轮不变但错误，不能声称数学收敛；末端额外8轮也没有成功排序。元素位置恢复在无合法链时缺少可解释的解码序列，条件指标为NA，不用前驱WC率冒充数组元素恢复率。

本次未人工注入错误，也未隔离“读取原输入重算”的解释，不能证明错误检测或真正Self-Correction。建议先修清A基线的语义状态和训练/推理契约，再决定B/C对照；本次没有启动重训或新B/C任务。

## 8. 文件与执行命令

新增而未改原文件：

- `evaluate_existing.py`：维度修复、strict加载、主评测、轨迹保存、完整性检查。
- `diagnose_feedback.py`：教师输入/初态/hidden分离对照及CLRS解码单元测试。
- `train_insertion_snapshot.py`：只读源代码快照。
- `evaluation_summary.json`、`loop_accuracy.csv`、`error_recovery.csv`、`sample_predictions.json`、`accuracy_vs_loop.png`。
- 远端`trajectories_n32.npz`、`trajectories_n64.npz`、`trajectories_n128.npz`保存每条记录、每一轮parent/i/j及原输入和最终GT。
- `execution.log`、`feedback.log`保存实际执行输出；原console.log不变。

远端输出根：`/nfs-data/sdd/cuiyuehan/loop_self_correction/new/insertion_sort/reports/insertion_sort_v1/eval_recovery/`。

实际主命令（bash）：

```bash
cd /nfs-data/sdd/cuiyuehan/loop_self_correction/new
export TMPDIR="$PWD/insertion_sort/reports/insertion_sort_v1/eval_recovery/tmp"
/data2/cuiyuehan/venvs/clrs-new/bin/python -u insertion_sort/reports/insertion_sort_v1/eval_recovery/evaluate_existing.py --device cuda:1 --out insertion_sort/reports/insertion_sort_v1/eval_recovery
/data2/cuiyuehan/venvs/clrs-new/bin/python -u insertion_sort/reports/insertion_sort_v1/eval_recovery/diagnose_feedback.py
```

主脚本拒绝覆盖已存在的evaluation_summary.json。重复执行需使用新的`--out`路径。此次另执行完整repeat目录复测，完整重复一致性记录见`reproducibility.json`。不以复测选择更好的指标。

所有评测在inference_mode、eval、requires_grad=False下运行；AdamW.step设置为禁止调用；未创建优化器；前后state_dict相等且grad全为None。无权重更新。旧checkpoint完整性由文件SHA256验证。

## 9. 完整重复评测验证

第二次独立执行相同checkpoint、相同数据协议的完整评测已经完成。n32/64/128的输入、每轮parent/i/j轨迹、主预算和额外8轮指标逐项一致；两份逐轮CSV字节一致。两次评测前后的checkpoint SHA256一致。验证输出见`reproducibility.json`，复测日志见`repeat_execution.log`。

末尾连续9个观测时刻，解码后的parent/i/j全部不变、但最终前驱仍错误的记录数分别为484/1024（n32）、75/1024（n64）、188/1024（n128）。这说明存在有限观察窗口内的错误状态停滞，不证明hidden收敛，也不能保证无限递归后保持不变。

复测使用上述主命令另指定`--out insertion_sort/reports/insertion_sort_v1/eval_recovery/repeat`；验证命令：

```bash
/data2/cuiyuehan/venvs/clrs-new/bin/python insertion_sort/reports/insertion_sort_v1/eval_recovery/verify_reproducibility.py
```
