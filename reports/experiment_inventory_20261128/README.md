# 实验代码与结果：统一入口

盘点时间：**2026-11-28 11:04:19 北京时间**。这是一次文档整理，不是新实验或结果重算。服务器只读，本地新增本目录；没有移动、删除、重命名原文件，没有启动任务或改变队列。

服务器工作根目录：`/nfs-data/sdd/cuiyuehan/loop_self_correction/algorithmic-generalization-transformer-architectures`。

本地工作目录：`C:/Users/lenovo/Documents/pku-self-correction`。本地并非服务器完整镜像：部分正式代码与结果只在服务器。`source_reports/` 是本次读取的报告副本，原文保留、来源与SHA256见REMOTE_SNAPSHOT.json；原报告中的旧路径、旧进度不自动变成当前事实。

## 从哪里看

- [看各实验完成了什么、发现了什么](<C:/Users/lenovo/Documents/pku-self-correction/reports/experiment_inventory_20261128/RESULTS_OVERVIEW.md>)
- [找训练、评测、语义验证和分析代码](<C:/Users/lenovo/Documents/pku-self-correction/reports/experiment_inventory_20261128/CODE_MAP.md>)
- [核对模型运行、checkpoint和DONE状态](<C:/Users/lenovo/Documents/pku-self-correction/reports/experiment_inventory_20261128/RUN_REGISTER.md>)
- [辨认旧版本、试跑与进行中的实验](<C:/Users/lenovo/Documents/pku-self-correction/reports/experiment_inventory_20261128/VERSION_BOUNDARIES.md>)
- [检索本次核对的331个代码/配置/报告文件](<C:/Users/lenovo/Documents/pku-self-correction/reports/experiment_inventory_20261128/FILE_INDEX.md>)

## 实验台账

|编号|实验|盘点状态|结果目录（服务器根目录下）|
|---|---|---|---|
|BFS-01|正式 2×2 训练与测试|已完成；24个运行具有 DONE|`bfs_2x2_v1/reports/formal_test_v1`|
|BFS-02|人工污染 Recovery|已有完整独立汇总|`reports/bfs_steering_v1`|
|BFS-03|旧 Steering Pilot|已完成；弱证据|`reports/bfs_steering_v1`|
|BFS-04|Loop4→12 状态转移审计|已完成|`bfs_2x2_v1/reports/state_transition_v1`|
|BFS-05|上一轮内部机制实验|已完成 Pilot；DAS/新Steering未执行|`bfs_2x2_v1/reports/error_mechanism_v1`|
|BFS-06|Phase8 Parent 更新机制|进行中；非最终结果|`bfs_2x2_v1/reports/parent_update_mechanism_v1`|
|DFS-01|早期 DFS 训练|6个未完成历史运行|`dfs_2x2_v1/runs/2L256_{A,B}_seed{42,1234,2025}`|
|DFS-02|稳定版重新排队批次|等待空闲GPU；24待运行、0运行|`dfs_2x2_v1/runs/stable_20261127`|
|INS-01|插入排序旧 A_seed42 评测恢复|已完成，结果为负|`insertion_sort/reports/insertion_sort_v1/eval_recovery`|
|INS-02|插入排序 A1–A4 协议消融|已有独立报告|`insertion_sort/reports/insertion_sort_v1/protocol_ablation_v2`|
|INS-03|插入排序 v2 TF / SS-Rollout|仅Smoke与5步试跑；正式训练未开始|`insertion_sort/reports/insertion_sort_v2`|

## 阅读顺序

先看正式测试，再看 Recovery，再看状态转移，最后看机制实验；Phase8暂时只读协议与状态，不使用未完成数据作结论。DFS先区分早期checkpoint和stable批次。插入排序先看v1主评测，再看协议消融，最后看尚未正式训练的v2。

## 边界

这份索引确认文件存在、运行标记和报告内容，不重新验证所有checkpoint内容或重新计算指标。没有读取大权重，也没有复制原始大数据。报告数值标明来源；活动目录只是时间点快照，可能在主任务继续运行后变化。

