# EXPERIMENT-077　广度优先搜索（BFS）历史实验复核

所属计划　[PLAN-012](../README.md) · [研究日志](../../Research%20Record.md#experiment-077) · [原实验归属](../../Research%20Record.md#discussion-005)

2026 年 12 月 13 日复核已有报告与源码。原实验由其他同学负责。本次未重新训练或运行模型评测。12 月 7 日的[审计记录](../results-bfs-audit/bfs-audit.md)及其数据文件保留原位。

## 逐种子数据出处

以下均来自 1,024 张 128 节点测试图。原报告以第 4 轮为主要比较时点，另列第 12 轮。两次读数来自同一份训练权重。模型 C 接受常规训练，模型 D 接受注错训练。

| 历史读数 | 原报告 |
| --- | --- |
| 四层、宽度 384，C 第 4 轮 | [综合报告 §5](https://github.com/WhenYouSingThatSong/algorithmic-generalization-transformer-architectures/blob/b177d6ed9d69c6ad1719397788cb264aafec88ef/bfs_2x2_v1/reports/formal_test_v1/FINAL_RESEARCH_REPORT.md#L73) |
| 四层、宽度 384，D 第 4 轮及第 12 轮 | [测试报告](https://github.com/WhenYouSingThatSong/algorithmic-generalization-transformer-architectures/blob/b177d6ed9d69c6ad1719397788cb264aafec88ef/bfs_2x2_v1/reports/formal_test_v1/TEST_EVALUATION_REPORT.md#L68-L70) |
| 四层、宽度 384，C 第 12 轮 | [配对分析](https://github.com/WhenYouSingThatSong/algorithmic-generalization-transformer-architectures/blob/b177d6ed9d69c6ad1719397788cb264aafec88ef/bfs_2x2_v1/reports/formal_test_v1/FACTORIAL_ANALYSIS.md#L30) |
| 两种规模在第 4 轮的 D − C | [配对分析](https://github.com/WhenYouSingThatSong/algorithmic-generalization-transformer-architectures/blob/b177d6ed9d69c6ad1719397788cb264aafec88ef/bfs_2x2_v1/reports/formal_test_v1/FACTORIAL_ANALYSIS.md#L21-L23) |

[逐种子摘录](../results-bfs-audit/bfs-per-seed-quoted.csv)按种子 42、1234、2025 排列。两层、宽度 256 的 C 与 D 在该条件下仅摘录到配对差值，未用均值或差值推算各自的逐种子分数。

## 指标与证据边界

[原评测代码](https://github.com/WhenYouSingThatSong/algorithmic-generalization-transformer-architectures/blob/b177d6ed9d69c6ad1719397788cb264aafec88ef/bfs_2x2_v1/analysis/formal_test_v1/evaluate_one.py#L39-L83)逐一检查可达性和前驱合法性，所有节点同时通过才计整图正确。可达非源节点允许选择任一条最短路上的合法前驱。整图全对率为零仍可能有许多节点答对。

[逐节点前驱合法率汇总](../results-bfs-audit/bfs-eight-rows.csv)给出三个种子的均值与样本标准差，只统计可达非源节点的前驱。它与整图语义全对率的判据和分母不同。依据[评估约定](../../Research%20Record.md#convention-004)，整图数据仅供追溯历史观察。缺少逐种子的完整节点结果，无法据此确认逐节点收益的稳定性。

## 注错与反馈

[连续模型的反馈代码](https://github.com/WhenYouSingThatSong/algorithmic-generalization-transformer-architectures/blob/9741242cc86a6161e2c2def86ed55b472f802380/bfs_2x2_v1/models/looped_bfs.py#L54-L64)传递前驱概率、可达概率和隐藏向量。[注错函数](https://github.com/WhenYouSingThatSong/algorithmic-generalization-transformer-architectures/blob/9741242cc86a6161e2c2def86ed55b472f802380/bfs_2x2_v1/models/corruption.py#L76-L90)只对前两项施加干预，原隐藏向量仍参与下一轮计算。仅凭这段代码，无法判断模型实际利用了多少未受扰动的信息。

[历史运行清单](../results-bfs-audit/bfs-runs.csv)列出 24 组训练的产物核查情况。未取得原始权重与逐步日志，未对差异作训练过程归因。
