# Algorithmic Self-Correction

Luminosyue 的 BFS、DFS 与插入排序实验代码、配置和研究说明。

本仓库是服务器实验源码与本地分析脚本的时间点快照。它包含代码和 Markdown 报告；模型权重、冻结数据、原始轨迹、生成表格/图表、日志和大归档保存在实验服务器，未随源码上传。运行实验仍需准备对应数据和 checkpoint，代码内历史绝对路径需按环境调整。

|项目|代码入口|实验说明|
|---|---|---|
|BFS 2×2|[bfs_2x2_v1](bfs_2x2_v1/)|[正式研究报告](bfs_2x2_v1/reports/formal_test_v1/FINAL_RESEARCH_REPORT.md)|
|BFS Recovery|[recovery_eval.py](bfs_2x2_v1/scripts/recovery_eval.py)|[Recovery汇总](reports/bfs_steering_v1/RECOVERY_FINAL_SUMMARY.md)|
|BFS 状态转移|[state_transition_v1](bfs_2x2_v1/reports/state_transition_v1/)|[状态转移分析](bfs_2x2_v1/reports/state_transition_v1/STATE_TRANSITION_ANALYSIS.md)|
|BFS 内部机制|[error_mechanism_v1](bfs_2x2_v1/reports/error_mechanism_v1/)|[机制结论](bfs_2x2_v1/reports/error_mechanism_v1/FINAL_MECHANISM_ANALYSIS.md)|
|BFS Phase8|[parent_update_mechanism_v1](bfs_2x2_v1/reports/parent_update_mechanism_v1/)|[协议](bfs_2x2_v1/reports/parent_update_mechanism_v1/PROTOCOL.md)；快照时正在进行，不是最终结论|
|DFS 2×2|[dfs_2x2_v1](dfs_2x2_v1/)|[审计记录](dfs_2x2_v1/reports/DFS_AUDIT.md)；旧审计进度不代表当前运行状态|
|插入排序|[insertion_sort](insertion_sort/)|[v1评测](insertion_sort/reports/insertion_sort_v1/eval_recovery/evaluation_report.md)、[v2训练状态](insertion_sort/reports/insertion_sort_v2/training_report.md)|

## 来源与复现边界

底层项目来自 [WhenYouSingThatSong/algorithmic-generalization-transformer-architectures](https://github.com/WhenYouSingThatSong/algorithmic-generalization-transformer-architectures)。原 [LICENSE](LICENSE) 和 [上游README](docs/UPSTREAM_README.md) 保留。依赖声明见 [requirements.txt](requirements.txt) 和 [requirements-lock.txt](requirements-lock.txt)；不同历史实验环境不一定相同。

[来源清单](_publication/SERVER_SOURCE_MANIFEST.json)记录服务器读取时间、上游提交和逐文件SHA256。本地与服务器同名但内容不同的文件保存在`_publication/local_variants/`，服务器版本是对应实验目录的主版本。本地补充文件见[清单](_publication/LOCAL_SOURCE_MANIFEST.json)。

旧报告包含原环境路径、已被更新的进度文字或未上传的大数据链接，应结合最新阶段报告阅读。正式测试、注入Recovery、机制Pilot和正在进行的Phase8不能混作一个实验。此快照没有启动训练、修改正式checkpoint或改变DFS队列。
