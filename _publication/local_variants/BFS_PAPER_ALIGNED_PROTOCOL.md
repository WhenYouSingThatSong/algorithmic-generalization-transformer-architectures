# BFS：对齐论文可迁移配置

用户已明确选择继续 BFS，而不是先运行原始 DAG 任务。本实验属于方法迁移。
主实现：服务器 `new/experiments/clrs_bfs_aligned.py`。
队列：`new/experiments/run_bfs_aligned.py`。
结果目录：`new/runs/bfs_paper_aligned_v1`。

## 参数与来源

| 参数 | A | B | C |
|---|---|---|---|
| 层数 | 2 | 4 | 2 |
| hidden | 256 | 384 | 256 |
| heads | 16 | 16 | 16 |
| 位置编码 | DeBERTa | DeBERTa | DeBERTa |
| attention/residual dropout | 0.1 | 0.1 | 0.1 |
| batch size | 32 | 32 | 32 |
| 固定训练集 | 50000 | 同一份 | 同一份 |
| epochs | 100 | 100 | 100 |
| 更新次数 | 156300 | 156300 | 156300 |
| AdamW lr | 0.001 | 0.001 | 0.001 |
| weight decay | 0.01 | 0.01 | 0.01 |
| betas / eps | (0.9,0.999) / 1e-8 | 相同 | 相同 |
| 学习率调度 | 无 | 无 | 无 |
| 梯度裁剪 | 无 | 无 | 无 |
| train n | 32 | 32 | 32 |
| seed | 42、1234、2025 | 相同 | 相同 |

A 的参数由发布 checkpoint 证实；B 架构由论文附录 B.5 证实，训练参数来自官方示例 YAML，尚未查到 B 实际运行 checkpoint。C 是扩展方案，借用 A 的架构，并非论文报告配置。

## 必须保留的任务适配说明

- 使用 `new/Simtransformer` 未修改的 TransformerEncoder，BFS 节点/邻居编码器和可变节点数指针头来自 v2 适配器。
- BFS 节点没有 DAG 表达式的因果 token 顺序，所以 graph attention 保留双向；与原始 causal attention 不同。DeBERTa 使用给定节点顺序，模型不保证节点置换等变。
- C 保留 v2 的 hidden-state 自主递归以及 soft pi/reach 反馈。A/B 使用离散 teacher 状态训练；因此 C 与 A/B 不只是噪声开关差异。
- A 不污染；B 每 batch 0.05 概率启用污染，刚被访问节点以 0.5 概率被选中并随机替换合法 pi/reach 值，允许抽到原值。
- C 同一污染日程，在实际回传 hidden 上加入 RMS 比例 sigma=0.1 的高斯噪声，属于研究扩展。
- teacher 状态、直接监督和停止逻辑沿用已验证 v2；不加入稳定停止或随机终态延长。
- FP32，matmul_precision=medium；采用 eager 执行，不启用原示例的 compile。属于执行方式差异，避免共享服务器编译开销；应随结果一起报告。

## 固定数据与预算

训练缓存：`new/runs/bfs_paper_aligned_data/train_n32.pt`，seed=710003。
每 epoch 对 50000 个索引无放回打乱，batch=32，最后 batch=16，不 drop_last。
每 epoch 1563 次更新，100 epochs 为 156300 次更新，500 万样本呈现次数。

验证：n=128、1000 张固定图，seed=810003；每 epoch 计算深度预算指标。
测试：n=32/64/128，每个规模 1024 张固定图，seed=910003。
数据被 A/B/C 与所有模型 seed 共享，以隔离模型随机性。未限制 BFS 轨迹到原始 DAG 的深度 6，否则会改变 CLRS 分布。

CLRS 正 num_samples 会预先生成数据；next(batch_size) 在该集合中有放回抽样。
新版明确调用 next() 取出完整集合，然后自主管理 epoch 和测试遍历。
此前把 v2 描述为“每次新生成样本”不准确，v2 的测试抽样也可能重复。
旧结果不与本次无放回测试结果混合汇总。

## 评测和 checkpoint

- 以第 100 epoch 的 last checkpoint 为主，不从测试曲线选最优步数。
- 保存固定 n/2、n、2n 预算和完整逐步曲线。
- 深度预算使用整个测试集的最大有效转移数 +1，明确标注真实深度信息。
- 指标：最终 CLRS pi 节点/整图正确率，最终 reach 正确率，联合整图正确率。
- 恢复诊断沿用 v2：从 teacher 终态字段注入离散损伤，记录 4 步恢复与无损对照；C hidden 来自模型。它不是自然错误后的自主恢复率，也不是连续噪声恢复率。
- 每 epoch 保存模型、optimizer、shuffle generator、Torch/CUDA RNG、更新次数，可在 epoch 边界恢复。
- config.json 记录源代码和训练缓存 SHA256；禁止参数不一致的续训。

## 执行与验证

9 次训练顺序执行，每次只使用一张 GPU；选择至少 24GB 空闲显存的设备，Torch 显存上限设为设备总量的 22%。与现有任务共享 GPU，速度可能波动。
启动前检查已验证：三组配置、真实 batch=32 的反向传播、padding 不影响 loss、C hidden 梯度、n=64/128 输入、固定缓存重载、33 样本完整遍历为 32+1。
队列遇到失败就停止并写 FAILED/BLOCKED，完成每个 seed 后自动评测并更新 summary.json 的均值和样本标准差。

这些是对齐可迁移配置的 BFS 实验，不能称为 Figure 4 原任务结果的严格复现。
