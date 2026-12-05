# PLAN-012　构造可观察的跨轮交接任务：最小实例与可区分性小试

2026-12-03 提议，12-04 登记。12-05 根据研究者决定实现带权单源最短路与图着色，支持固定权重改变图规模和推理轮数。当前交付为任务原型及正确性验收，正式 ID 训练和干净 OOD 比较属于后续实验。[主文档中的计划条目](../Research%20Record.md#plan-012) · [DECISION-003](../Research%20Record.md#decision-003)

- [带权最短路与图着色](graph_tasks/README.md) 提供任务定义、运行命令、扰动规则、逐轮指标及局部修补探针。
- [分层 min-plus DAG](loop_grid/README.md) 提供原有四格交接对照。
