# PLAN-012　跨任务检验自纠错训练的 OOD 收益

本阶段比较五项任务。先建立各自的常规基线，随后在同一任务和骨干内比较普通训练 C 与自纠错训练 D，观察差异能否迁移到无人工注错的 OOD 测试。带权最短路与图着色已支持四格训练与评估。Beyond 的多项式迭代、有限状态函数复合、知识图谱关系遍历均可用 MR 骨干运行 C/D，并保留普通 DR 基线。五项任务的运行方式、干预语义、对照分母及完整源码见[可独立转发的说明](five-task-design-review.zh.md)。正式的拟合与收益结论留给后续实验。[五任务与模型说明](tasks.md) · [本阶段决定](../Research%20Record.md#decision-004)

- [带权最短路与图着色](graph_tasks/README.md) 提供任务定义、运行命令、扰动规则、逐轮指标及局部修补探针。
- Beyond 的任务目录为[多项式](beyond_tasks/polynomial/)、[函数复合](beyond_tasks/fsc/)和[知识图谱](beyond_tasks/kg/)，共用一个[训练与评估入口](beyond_tasks/run.py)。
- [分层 min-plus DAG](loop_grid/README.md) 是早期任务构造原型，保留原有四格交接对照。[最初计划](../Research%20Record.md#plan-012) · [两项图任务决定](../Research%20Record.md#decision-003)
