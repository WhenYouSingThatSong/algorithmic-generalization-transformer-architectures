# 实验结果概览

截至 2026-11-28 11:04:19 北京时间。这里整理已有证据，不重新计算指标，不合并不同实验的分母。

## BFS：结果最完整

**正式模型**：实际查到24个正式运行均有DONE；正式测试原始文件有72个graphs.npz与72个loops.json。2L256/4L384、A/B/C/D、三个Seed分别统计。A/B为离散反馈，C/D为连续反馈；B/D有纠错训练。

报告入口：[正式研究报告（本次只读副本）](<C:/Users/lenovo/Documents/pku-self-correction/reports/experiment_inventory_20261128/source_reports/bfs_2x2_v1/reports/formal_test_v1/FINAL_RESEARCH_REPORT.md>)。其中“Recovery仍在运行”的文字是早期状态，Recovery当前以稍后的独立汇总为准。

**Recovery**：[完整Recovery汇总](<C:/Users/lenovo/Documents/pku-self-correction/reports/experiment_inventory_20261128/source_reports/reports/bfs_steering_v1/RECOVERY_FINAL_SUMMARY.md>)记录72/72文件、24模型、1728条件、24个零eligible条件（率为NA）。自然起点、教师起点、Parent/Reach/Joint污染不能混为一个恢复率。

**自然状态转移**：[状态转移报告](<C:/Users/lenovo/Documents/pku-self-correction/bfs_2x2_v1/reports/state_transition_v1/STATE_TRANSITION_ANALYSIS.md>)。4L384 D的n32三Seed合计1540张起初正确图退化；n128合计703张错误图恢复、9张正确图退化，改善主要来自seed42。整图准确率净增长不意味着所有个体都改善。

**机制Pilot**：[机制总报告](<C:/Users/lenovo/Documents/pku-self-correction/reports/experiment_inventory_20261128/source_reports/bfs_2x2_v1/reports/error_mechanism_v1/FINAL_MECHANISM_ANALYSIS.md>)。C/D×三Seed×两规模，128图表征评价、8图因果小试。开发集选出的Hidden+基线在12组最终评价中11组AUROC下降；尚未证明主动错误检测。DAS与新因果Steering未执行是门槛未满足，不是测得零效果。

**Phase8**：正在运行。盘点时有C组三Seed的n32 Pilot DONE，尚无evaluation DONE和最终结论报告。主任务继续写入中，本索引没有评估或修改这些结果。

## DFS：代码准备与训练进度分开

历史目录有6个2L256 A/B checkpoint运行，均无DONE；最后记录的step为824–2260，不能代表完成正式训练。详见RUN_REGISTER.md。

新的`stable_20261127`目录为空；最新队列记录pending=24、running={}，表示新批次仍在等待空闲GPU。[60项测试记录](<C:/Users/lenovo/Documents/pku-self-correction/reports/experiment_inventory_20261128/source_reports/dfs_2x2_v1/reports/continue_20261127/verified_tests.json>)为60通过、0失败；这是代码验证，不是模型性能。旧DFS审计中“没有checkpoint”的描述已过时。

因此现在不能给出完整DFS 2×2性能对比，也不能用旧训练loss推断泛化或自纠错能力。

## 插入排序：已完成诊断，正式改进训练未开始

[v1评测恢复报告](<C:/Users/lenovo/Documents/pku-self-correction/reports/experiment_inventory_20261128/source_reports/insertion_sort/reports/insertion_sort_v1/eval_recovery/evaluation_report.md>)：已有A_seed42在原自由递归协议加必要位置域修复后，n32/64/128排序成功率均为0，均无合法完整链。n32教师强制单步前驱准确率98.4786%不等于最终排序成功率。测试存在重复输入，1024条记录不能写成1024个独立样本。

[A1–A4协议消融报告](<C:/Users/lenovo/Documents/pku-self-correction/reports/experiment_inventory_20261128/source_reports/insertion_sort/reports/insertion_sort_v1/protocol_ablation_v2/evaluation_report.md>)：用于区分CLRS初态与Hidden反馈差异，和v1主结果属于不同协议。

[v2训练报告](<C:/Users/lenovo/Documents/pku-self-correction/reports/experiment_inventory_20261128/source_reports/insertion_sort/reports/insertion_sort_v2/training_report.md>)与[v2评测报告](<C:/Users/lenovo/Documents/pku-self-correction/reports/experiment_inventory_20261128/source_reports/insertion_sort/reports/insertion_sort_v2/evaluation_report.md>)：A-TF-Continue、A-SS-Rollout没有正式训练权重，仅Smoke和5步试跑。A4参考复算n32前驱准确率19.7784%，排序成功仍为0；这不是新训练的成绩。新两组性能必须记NA。

## 不应混用的数值

1. 自然循环恢复与人工注入恢复。
2. 节点/目标正确率与整图Semantic FS。
3. Exact匹配与语义合法替代Parent。
4. 前驱字段准确率与完整排序成功率。
5. 训练loss、单步教师强制准确率与自由递归测试成功率。
6. Smoke/试跑/历史未完成checkpoint与正式完成模型。
7. 三个训练Seed与同一模型内的多张图。

