# BFS / DFS 研究索引

当前分支保留训练、评测、Recovery 和必要测试。详细历史报告与机制分析代码固定链接到整理前的提交 `b177d6e`，避免与当前入口混杂。

| 研究 | 历史入口 | 说明 |
|---|---|---|
| BFS 正式测试 | [报告](https://github.com/WhenYouSingThatSong/algorithmic-generalization-transformer-architectures/blob/b177d6ed9d69c6ad1719397788cb264aafec88ef/bfs_2x2_v1/reports/formal_test_v1/FINAL_RESEARCH_REPORT.md) | 与注入恢复分开 |
| BFS Recovery | [汇总](https://github.com/WhenYouSingThatSong/algorithmic-generalization-transformer-architectures/blob/b177d6ed9d69c6ad1719397788cb264aafec88ef/reports/bfs_steering_v1/RECOVERY_FINAL_SUMMARY.md) | 保留合格样本分母 |
| BFS 状态转移 | [分析与代码](https://github.com/WhenYouSingThatSong/algorithmic-generalization-transformer-architectures/tree/b177d6ed9d69c6ad1719397788cb264aafec88ef/bfs_2x2_v1/reports/state_transition_v1) | 区分恢复、保持、退化和持续错误 |
| BFS 机制探索 | [实验与报告](https://github.com/WhenYouSingThatSong/algorithmic-generalization-transformer-architectures/tree/b177d6ed9d69c6ad1719397788cb264aafec88ef/bfs_2x2_v1/reports/error_mechanism_v1) | 状态依赖不等于主动错误检测 |
| BFS Phase8 | [Parent更新机制](https://github.com/WhenYouSingThatSong/algorithmic-generalization-transformer-architectures/tree/b177d6ed9d69c6ad1719397788cb264aafec88ef/bfs_2x2_v1/reports/parent_update_mechanism_v1) | Frozen C/D、三Seed；代码和报告的原始归档 |
| DFS 审计 | [历史审计](https://github.com/WhenYouSingThatSong/algorithmic-generalization-transformer-architectures/blob/b177d6ed9d69c6ad1719397788cb264aafec88ef/dfs_2x2_v1/reports/DFS_AUDIT.md) | 历史进度，不代表当前已完成 |

历史提交未包含大部分原始数据、轨迹和权重。结果复核仍需对应服务器资产，不应把报告链接当成完整数据交付。
