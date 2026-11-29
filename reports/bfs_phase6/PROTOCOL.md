# Phase6：冻结模型探索性干预协议

本协议在观察干预结果前制定。所有九模型、全部三个规模均参与。n128取原固定测试集中最早的32张存在深度≥2节点的图，n32/n64各取最早16张；同规模各模型共享图ID。每图选最小编号的深度≥2节点v，u=canonical_parent(v)为其上游；u不是source。选择只依赖原图/标签，不依赖模型成功与否。seed固定为6062026。有限样本是机制探索，不替代Phase5的1024图性能。

从原始initial运行4次step，再干预并追加8次更新（总loop5～12）。0次追加对应干预后的状态。重启对照用相同8次剩余更新，另运行至12步报告相同累计更新预算，不能把restart步数冒充全局loop。

## 状态条件

父子四条件共用相同背景p/r/h。将u/v的Parent反馈行设为one-hot：正确时u指向gt[u]、v指向u；错误时指向自身（深度>0，确定违反最短距离）；两节点Reach统一设1。A=都正确，B=仅u错误，C=仅v错误，D=都错误。额外Pending条件使v=self且Reach=0、u正确。Pending是明确的“未完成编码”，不得与已完成算法的自然错误混称。

上述是人工控制字段，与自然free-running状态分开报告；C的hidden不随字段强制改变，因此可能产生hidden/字段不一致。所谓正确child是局部parent+reach正确；B中其完整预测parent链因u错误可无效。合法非canonical保持有效，不强制把其自然输出重标为错误。

另设natural_clean、natural_bad_child：只把自然v的parent反馈行替换成self，其他字段不动，报告实际改动和污染前有效分母。C与A/B相同的one-hot干预改变了概率熵，不能把跨组差异完全归因于latent离散性。

## 路径干预

每种消融都有paired_clean（父子A）与paired_dirty（父子D）对照：

- static_off：后续source显式特征置0；degree特征置0；graph邻接聚合置0；edge_bias中的adj通道置0。保留位置、eye、parent对角线、p@base、r与hidden。原图不变，oracle不变。此消融依然改变分布且hidden可能缓存输入，不能单独证明重算。
- parent_read_off：后续p@base通道置0；其余parent路径（对角项、edge bias）保留。命名只指这个明确读入通道，不能声称删除了全部parent依赖。
- hidden_off：后续hidden_input贡献置0；A/B本来不使用它，作为负对照。

因果patch（paired A和D均执行）：第5轮仅将p@base激活替换为同步clean A donor；第5轮仅将v的encoder输出z替换为clean A donor。前者测试读入通道，后者对q/k/readout/后续hidden的局部计算激活作联合恢复，不称为“纯write门”。

hidden噪声：对u/v的hidden加RMS*0.1 Gaussian，固定同一模型同一图同一噪声，使用训练clamp_min(.1)尺度。natural_clean为对照。hidden_patch在第一轮受损计算之后、第二次更新前，将u/v hidden替换为同刻natural clean donor；另给无噪声同样patch的clean control。其他字段不改。A/B预期为无效路径负对照，仍检查实际结果。

## 记录与归因

没有显式read/compute/write gate：每轮无条件计算并写回新p/r，C写回z。因此retention只表示解码字段未变。记录p@base及hidden/z向量、target注意力至u/预测parent、candidate parent/reach、候选概率/margin/entropy、字段与张量变化。注意力只描述关联，因果依赖由配对路径干预检验。

每个step报告全图Exact/Semantic、target局部语义、预测链、非法reach、canonical mismatch；转移分母是干预时有效/无效集合，空分母NA。Recovery/Regression/Retention分别对起始无效/有效/有效目标计算；retention另报告保持原解码parent。Error propagation比较父子B与A：仅纳入同刻A的child有效但B无效的图；本地有效性与链有效性分开。

图与seed均保留独立结果，不能把节点当独立样本。九模型的training设计存在容量、教师输入/自由递归、连续反馈混杂，不能据此因果认定“纠错训练改变了重算倾向”。C1234与C2025作为既有结果驱动案例明确标为探索性。
