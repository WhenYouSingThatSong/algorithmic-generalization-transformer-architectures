# 代码地图

所有服务器路径均相对于 `/nfs-data/sdd/cuiyuehan/loop_self_correction/algorithmic-generalization-transformer-architectures`。新读者不要从根目录散落的历史脚本推断当前正式入口。

|任务|训练/模型|数据、语义、污染与反馈|评测与汇总|
|---|---|---|---|
|BFS 正式2×2|`bfs_2x2_v1/scripts/train.py`；`models/looped_bfs.py`；`configs/`|`bfs_2x2_v1/core/data.py`、`core/semantics.py`；`models/rollout.py`、`models/corruption.py`|`scripts/evaluate.py`、`scripts/recovery_eval.py`、`scripts/summarize.py`|
|DFS 当前实现|`dfs_2x2_v1/scripts/train.py`；`core/model.py`；`configs/`|`dfs_2x2_v1/core/rollout.py`、`core/state.py`、`core/corruption.py`、`core/semantics.py`；`data/`|`scripts/evaluate.py`、`scripts/recovery_eval.py`；活动队列在`reports/continue_20261127/`|
|插入排序历史模型|`insertion_sort/train_insertion.py`、`encoder_config.py`|按原CLRS字段解释；pred是前驱指针，不是排列；原模型i/j输出域修复在独立评测中|`insertion_sort/reports/insertion_sort_v1/eval_recovery/evaluate_existing.py`|
|插入排序协议消融|复用历史A_seed42权重|`insertion_sort/reports/insertion_sort_v1/protocol_ablation_v2/protocol_implementation_audit.md`|同目录`run_protocol_ablation.py`|
|插入排序v2|`insertion_sort/v2/train_a_rollout.py`|`insertion_sort/v2/protocol_metrics.py`；配置见`reports/insertion_sort_v2/experiment_config.json`|同入口与同报告目录；正式训练未开始|

## BFS 分析代码和结果配对

|阶段|代码|输出入口|
|---|---|---|
|Recovery完整汇总|`reports/bfs_steering_v1/summarize_recovery.py`、`enrich_recovery.py`|`RECOVERY_FINAL_SUMMARY.md`与`RECOVERY_ALL_CONDITIONS.csv`|
|旧Steering Pilot|`reports/bfs_steering_v1/steering_pilot.py`|`STEERING_PILOT_REPORT.md`、`STEERING_RESULTS.csv`、`STEERING_CONTROLS.csv`|
|状态转移|`bfs_2x2_v1/reports/state_transition_v1/collect_snapshot.py`、`analyze_transitions.py`、`finish_audit.py`|`STATE_TRANSITION_ANALYSIS.md`与NODE/GRAPH_TRANSITIONS.csv|
|上一轮机制实验|`error_mechanism_v1/run_experiments.py`、`run_causal.py`、`run_first_correct_freeze.py`|`FINAL_MECHANISM_ANALYSIS.md`；复现顺序见`REPRODUCE.md`|
|上一轮统计|`error_mechanism_v1/analyze_probes.py`、`analyze_results.py`、`analyze_transfer.py`、`summarize_probes.py`|Probe、因果、复用CSV；`figures/`|
|Phase8（进行中）|`parent_update_mechanism_v1/run_phase8.py`、`phase8_runtime.py`、`causal_runtime.py`|`PROTOCOL.md`、`raw/`、`gates/`、`logs/`；不是已完成报告|

上表error_mechanism_v1与parent_update_mechanism_v1均位于`bfs_2x2_v1/reports/`。完整已核对的实际文件名见FILE_INDEX.md。这里只提供导航，不给自动启动命令，避免与运行中的队列重复。

