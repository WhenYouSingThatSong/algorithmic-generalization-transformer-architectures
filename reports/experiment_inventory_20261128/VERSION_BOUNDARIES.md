# 版本和历史边界

本次仅新增索引与报告只读副本；不做物理搬迁。已有代码有跨目录导入和固定路径，活动任务可能正在读取，目录重排需要另行明确范围后再做。

|容易混淆的入口|实际含义|当前应使用什么|
|---|---|---|
|根目录CURRENT_BFS_README.md|2026-11-23前后历史入口，指向旧new/路径和早期A/B/C实验|正式2×2看bfs_2x2_v1/；路径以本次核实sdd仓库为准|
|formal_test_v1/FINAL_RESEARCH_REPORT.md中的“Recovery还在跑”|正式测试报告写作时的旧进度|Recovery完成状态以reports/bfs_steering_v1/RECOVERY_FINAL_SUMMARY.md为准|
|error_mechanism_v1/preliminary/|已被修正的探索性Probe输出|最终ERROR_PROBE_RESULTS.csv与probe_parts；不要将preliminary混入统计|
|parent_update_mechanism_v1/raw/|正在生成的Phase8中间结果|等待主任务正式报告与完成标记；本索引不替它下结论|
|dfs_2x2_v1/reports/DFS_AUDIT.md中的“没有checkpoint”|早期审计的历史状态|目前6个早期运行有checkpoint但无DONE；stable批次另计|
|dfs_2x2_v1/models/dfs_rollout.py|历史教师锚定窗口实现|当前训练入口及core/rollout.py；不要只看旧文件推断当前协议|
|dfs_2x2_v1/runs/与runs/stable_20261127/|不同训练批次|配置、完成状态和结果分开记录|
|insertion_sort/reports/insertion_sort_v2/|包含旧模型参考复算、Smoke和5步试跑|不是新两组正式训练结果；新组仍NA|
|README中的建议或旧实验组名|并非实际完成情况；历史插排组别定义也未必等同BFS2×2|以每个版本实际配置、checkpoint元数据和结果报告为准|

## 后续新增实验的登记方式

每个独立实验保留：协议、实际代码入口、配置与Seed、数据划分、checkpoint来源、原始结果、分析脚本、最终报告、完成/失败状态。新版本新增目录和索引记录，不把旧版数字静默替换。当前索引已将这些入口连接起来，但没有把缺失记录补造成存在。

