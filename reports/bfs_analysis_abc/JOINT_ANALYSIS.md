# BFS ABC：训练拟合、验证与测试联合分析

分析覆盖 ABC 三组、每组三个 seed（42/1234/2025），每个 run 100 epochs、156300 updates。测试使用固定 n=32/64/128 数据和当前深度预算。训练脚本实际保存并评测最后一个 epoch，没有按 validation 选择 checkpoint。

## 数据可用性

日志已有每个 epoch 的 total training loss、validation node/reach/graph/joint accuracy，以及最终 checkpoint 的测试逐步曲线。日志没有保存 validation loss、训练集 accuracy、pointer CE/reach BCE 分解、array/intermediate state accuracy，也没有保存 validation-best checkpoint。因此这些指标不能从现有日志可靠恢复，不能补造数值。

## 训练与验证

|组|seed|最终 train loss|最终验证 node|最终验证 reach|最终验证 FS|验证 FS 历史最佳 / epoch|
|---|---:|---:|---:|---:|---:|---:|
|A|42|0.000171|0.78%|0.78%|0%|82.50% / 93|
|A|1234|0.000118|30.07%|50.21%|0%|31.10% / 91|
|A|2025|0.000125|15.59%|21.34%|0%|44.60% / 49|
|B|42|0.000709|81.55%|100%|0%|14.70% / 91|
|B|1234|0.000682|84.44%|100%|0%|13.60% / 57|
|B|2025|0.000641|43.87%|74.60%|0%|21.80% / 48|
|C|42|0.000190|94.41%|100%|1.40%|61.10% / 63|
|C|1234|0.001943|97.33%|100%|15.60%|40.70% / 54|
|C|2025|0.000244|89.57%|100%|1.10%|85.10% / 71|

A/B/C 都能将训练 total loss 降到约 1e-4～2e-3，说明都具有较强训练拟合能力。C seed1234 的最终 loss 高于其历史最低值，显示后期有波动。验证 Fully Solved 在最后 epoch 与历史最佳差异很大；这说明最后 checkpoint 不是验证最佳 checkpoint，不能把最后测试结果称为 validation-selected 结果。

## 测试结果（最后 checkpoint）

|组|n=32 FS均值±std|n=64 FS均值±std|n=128 FS均值±std|n=128 node均值±std|n=128 reach均值±std|
|---|---:|---:|---:|---:|---:|
|A|100.00±0.00%|79.95±14.49%|0.00±0.00%|14.84±14.20%|23.05±24.29%|
|B|99.90±0.10%|72.56±6.33%|0.00±0.00%|69.70±23.26%|92.02±13.82%|
|C|100.00±0.00%|53.26±38.13%|6.02±9.08%|94.07±3.45%|100.00±0.00%|

## 解释边界

- 训练拟合：三组都能降低训练 total loss，现有证据不支持“某组完全没有学会”。
- 验证泛化：验证指标跨 epoch 和 seed 波动明显；最后 epoch 不等于验证最佳。
- OOD 测试：C 最后 checkpoint 在 n=128 的 node/reach/FS 均值高于 A/B，但 seed 方差较大，且没有按 validation 选 checkpoint。
- B 相对 A 同时改变了模型容量（4层/384 vs 2层/256）和离散污染训练，不能把差异单独归因于 Self-Correction。
- C 同时改变了连续反馈、hidden feedback 和 Gaussian corruption；不能把 C 的优势单独归因于噪声纠错。
- n=128 的性能下降同时伴随验证不稳定，因此当前不能分离过拟合、优化波动、位置/聚合架构和任务分布变化的贡献。

## 已生成图表

位于 `reports/bfs_analysis_abc/`：

- `training_loss_vs_epoch.png`
- `validation_node_accuracy_vs_epoch.png`
- `validation_reach_accuracy_vs_epoch.png`
- `validation_fully_solved_vs_epoch.png`
- `train_validation_overlay_explicitly_different_scales.png`
- `test_fully_solved_vs_graph_size.png`
- `test_fully_solved_vs_recurrent_iterations.png`

训练/验证叠图使用不同量纲，仅用于时间对照，不能当作同尺度 loss 比较。

严格满足导师要求的下一步是新建独立日志协议，补记录 train/validation pointer CE、reach BCE、total loss、训练集/验证集状态准确率，并按验证指标保存 best checkpoint；不能覆盖本轮结果。
