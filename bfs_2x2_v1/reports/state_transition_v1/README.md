# State Transition v1 独立审计

入口：[STATE_TRANSITION_ANALYSIS.md](STATE_TRANSITION_ANALYSIS.md)。

- [STEERING_100_PERCENT_AUDIT.md](STEERING_100_PERCENT_AUDIT.md)：逐条件分子/分母及目标与整图区别。
- [SELF_CORRECTION_EVIDENCE.md](SELF_CORRECTION_EVIDENCE.md)：证据强弱与尚缺因果实验。
- `NODE_TRANSITIONS.csv`、`GRAPH_TRANSITIONS.csv`：72组正式测试端点四格计数。
- `PARENT_CHAIN_TRANSITIONS.csv`：严格祖先链的端点转移。
- `STATE_TRANSITION_COUNTS.csv`：统一长表，必须按dataset、unit、condition/start/corruption/control区分，不能混合分母。
- `LOOP_TRANSITION_CURVES.csv`：全部72组正式测试的12组相邻轮节点/图计数。
- `GRAPH_TRAJECTORY_DETAILS.csv`：每图Loop0–12有效性序列及首次恢复/翻转历史。
- `RECOVERY_DENOMINATOR_AUDIT.csv`：72原Recovery文件的1728条件。
- `PILOT_TRANSITIONS.csv`、`PILOT_DENOMINATOR_DETAILS.csv`：Pilot所有模型、条件、控制。
- `CAPACITY_GROUP_SEED_COMPARISON.csv`：三个训练Seed等权均值、样本SD及定义数量。
- `ERROR_TYPE_BREAKDOWN.csv`、`REGRESSION_STRATA.csv`、`D_NODE_CHANGE_DETAILS.csv`：错误类型、在险分母和具体节点定位。
- `MISSING_DATA_AUDIT.csv`：无法从已有轨迹恢复的字段；NA不代表零。
- `SOURCE_MANIFEST.json`、`MODEL_MANIFEST_AUDIT.csv`、`RAW_FILE_FIELDS.csv`：路径、hash、身份和数组结构。
- `derived_states/`：独立重算的节点Joint、严格Chain及图有效性数组。
- `figures/`：10张独立PNG，包含所要求的6种比较及D核心案例放大图。

所有图号/节点号为0-based，均对应冻结测试集原始顺序。正式每个模型×规模1024图；不同模型与Seed使用同一冻结图，不是额外独立采样。

数值列约定：IV=初始Invalid、最终Valid；VV、VI、II同理。`*_rate`是0–1比例，`*_percent`是0–100百分数。`IV_fraction_total`等是占全部单位比例，不能当条件恢复率。零分母为NA。不同数据来源适用字段不同，统一长表中未适用身份字段为空；测得的未定义率为NA。

## 本地复算

Python依赖：numpy、matplotlib、Pillow。解压交付包后，在此目录运行：

```sh
python analyze_transitions.py
python finish_audit.py
python package_audit.py
```

`source_snapshot.zip`包含原始预测、聚合诊断、Recovery文件、Pilot逐图指标、配置和三个测试图数据字段的无损NumPy副本，不包含checkpoint权重。数据原文件SHA256已在服务器验证，快照内部源文件hash在分析时逐一验证。

`collect_snapshot.py`仅用于从原服务器重新采集，输出仍限制在本独立目录；正常复算不必再次连接服务器。复算不会读取或修改任何模型权重。

`finish_audit.py`补充图表和检查；`package_audit.py`生成交付包及SHA256。图表已检查文字、图例、坐标轴和NA显示。checkpoint二进制没有重新hash，记录采用正式manifest并核实路径/stat；不能把它写成此次重新验证了权重hash。

## 观察边界

正式逐节点预测只保存Loop4/12，中间轮只有节点转移聚合计数；不能恢复同一节点的首次/持续/短暂恢复身份。逐图0–12历史完整，可直接追踪这些行为。没有Loop13之后的正式轨迹，无法判断Loop12正确的未来稳定性。原Recovery的n32注入是Loop5，post8结束于Loop13，与正式Loop4→12不同。
