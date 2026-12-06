# PLAN-012　跨任务检验自纠错训练的 OOD 收益

本阶段比较同一任务和骨干下的普通训练 C 与自纠错训练 D，考察收益能否迁移到干净 OOD 测试。当前训练 CLRS Bellman–Ford 和 Beyond 的三个 MR 任务，每项 C/D 各跑种子 17、18、19。D 用任务参考轨迹筛选异题供体。三着色的配置来源待定。[任务、配置与依据](tasks.md) · [远端训练命令](author_c/README.zh.md)

原型入口保留图任务的四格训练与评估，以及序列任务的 MR C/D 和普通 DR。原型的注错方式、对照分母及源码见[设计说明](five-task-design-review.zh.md)。[本阶段决定](../Research%20Record.md#decision-004)

- [带权最短路与图着色](graph_tasks/README.md) 提供任务定义、运行命令、扰动规则、逐轮指标及局部修补探针。
- Beyond 的任务目录为[多项式](beyond_tasks/polynomial/)、[函数复合](beyond_tasks/fsc/)和[知识图谱](beyond_tasks/kg/)，共用一个[训练与评估入口](beyond_tasks/run.py)。
- [分层 min-plus DAG](loop_grid/README.md) 是早期任务构造原型，保留原有四格交接对照。[最初计划](../Research%20Record.md#plan-012) · [两项图任务决定](../Research%20Record.md#decision-003)
