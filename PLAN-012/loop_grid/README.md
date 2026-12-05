# 分层 min-plus DAG 的 Loop Transformer 2×2

这套实现用一个候选任务接通四种训练条件。四格共用图生成器、逐轮标签、不可变输入、编码器、读出头和评估集。默认只切换跨轮通道和训练时是否扰动。

| 跨轮通道 | 普通训练 `normal` | 纠错训练 `self_correction` |
| --- | --- | --- |
| `discrete` | 每个非源槽的 VALUE 取 argmax，重新嵌入后交给下一轮 | 在选中的边界替换 VALUE 符号，再重新嵌入 |
| `continuous` | 每个非源槽交出本轮隐藏向量 | 在同一边界替换整个槽的交接向量 |

## 运行

在仓库根目录使用已有的 `looped-repro` Python 环境。第一条只跑离散普通训练，第二条跑完整矩阵，第三条独立加载指定权重复评。省略 `--steps` 使用配置里的训练步数，省略 `--output` 只向终端输出 JSON。保存时为每格创建独立目录，同名结果会提示冲突。

```powershell
python PLAN-012/loop_grid/run.py train --channel discrete --training normal --steps 3
python PLAN-012/loop_grid/run.py train --steps 3 --output PLAN-012/loop_grid/runs/smoke
python PLAN-012/loop_grid/run.py eval PLAN-012/loop_grid/runs/smoke/continuous-self_correction/model.pt
python -m unittest discover -s PLAN-012 -p test_loop_grid.py -v
```

`--channel discrete` 单独运行离散的两格。用 `--config PATH` 读取自己的 YAML，可以通过 `--device cuda` 选择设备。各格使用相同初始化种子、训练图流和评估图流。训练图、评估图和扰动抽样分别使用独立的随机数生成器。模型和评估配置保存在 `model.pt`，计数保存在 `metrics.json`。

## 一张图怎样跨轮计算

一层有固定数量的槽。第 0 层保存输入整数，每个后续槽从上一层选两个不同的父槽并各带一个非负边权。槽值为两项“父值 + 对应边权”的较小者。第 1 轮监督第 1 层解析，此后每轮推进一层。已经解析的值一直保留，尚未到达的槽以 `EMPTY` 为逐轮目标。标签来自独立的整数动态规划。

模型逐轮接收槽地址、两个有序父地址及其各自边权。源槽在每次交接后恢复为输入值的嵌入，内部槽初始为 `EMPTY`。默认情况下，模型输入里没有轮号、已解析标志和内部槽的真值。所有层按拓扑顺序排列，沿用基线的因果自注意力，每个槽可访问之前的槽。这个设定允许从可见的较早层取信息，图深度本身不保证模型实际用了相同轮数。

## 可以调什么

默认值和可选项见 [config.yaml](config.yaml)。

| 配置 | 对应的实现 |
| --- | --- |
| `task.depth / layer_width` | 内部层数、每层槽数。两父槽互异，因此层宽至少为 2。 |
| `task.source_max / edge_max` | 整数均从 0 起。值词表覆盖到 `source_max + depth × edge_max`，另加一个 `EMPTY`。改变这些上界或深度会改变词表，本版每个训练实例使用固定深度。 |
| `task.hold_rounds` | 所有层解析后再运行的轮数，标签维持最终解。 |
| `model.hidden_size / num_layers / num_heads / dropout` | 每轮编码器的宽度、块数、头数和 dropout。所有轮共享权重。 |
| `model.continuous_carry_size` | 默认为完整隐藏宽度。设成整数 `k` 时，连续槽写入只保留前 `k` 个可变坐标，其他坐标填零。该轮读出和下一轮都见到同一份受限写入。每轮编码器本身仍用原宽度。此项同时限制连续槽的读出输入，`k` 衡量坐标数，不提供有效信息量的比特估计。 |
| `model.continuous_gradient` | `full` 允许未来损失沿交接向量回传，`detach` 在轮间切断这条路径。二者前向值相同，各轮读出仍受本轮损失监督。离散 argmax 自然截断这条路径。 |
| `training.discrete_feedback` | 默认 `predicted`。可选 `teacher_forced` 在训练交接时使用该轮标签，扰动施加在这份交接上。评估始终使用模型自己的写入。 |
| `training.supervision` | `all` 监督所有轮的所有非源槽，包含尚未解析的 `EMPTY`。`resolved` 只监督已经解析的非源槽。交叉熵按选中项等权平均。 |
| `corruption.after_round / scope / slot_rate` | 每批在一个交接边界扰动，可指定轮号或随机抽样。`resolved` 选所有已解析非源槽，`frontier` 只选刚解析的一层。每个合格槽独立按概率抽取，最后一轮之后没有交接。 |
| `training.steps / batch_size / learning_rate / seed / eval_batches` | 优化预算、批量、AdamW 学习率、随机种子和配对评估批数。供体来自同批其他图，批量大小也会影响供体的可用性。 |

## 扰动和评估的含义

每次替换都来自同一轮、同一槽地址的另一张图，要求两个槽的整数真值不同。供体取自替换前的同批写入，因此不需要额外的模型前向，也不会沿供体路径向另一张图反传。图的结构字段和原始输入始终来自接收方。默认离散模型接收供体实际预测的符号，连续模型接收其整份槽向量。供体可能预测错，即便真值不同，两个读出也可能相同。整槽替换也可能同时改变 VALUE 以外的信息。

评估给每个模型同一批图的干净版本与替换版本。`final_accuracy` 衡量最终轮所有非源槽，`frontier_accuracy` 只统计各层首次应解析时的读出。扰动日志按以下口径计数：

| 字段 | 计数对象 |
| --- | --- |
| `requested / applied` | 抽中的槽数 / 找到合格供体并实际替换的槽数 |
| `changed / spoiled` | 替换前后 VALUE 符号不同的槽数 / 原本正确、替换后错误的槽数 |
| `repaired_next / repaired_final` | 在 `spoiled` 里，下一轮 / 最终轮重新读对的槽数 |

计算条件恢复率时使用 `spoiled` 作分母，分母为零时没有可估计的恢复率。评估使用的扰动与训练配置同型，普通训练的模型也接受相同评估。

## 文件与基线

- [task.py](task.py) 生成图，并单独计算逐轮标签。
- [model.py](model.py) 直接使用原仓库的 [TransformerEncoder](../../Simtransformer/simtransformer/model_base.py) 和 [DeBERTa 配置](../../experiments/configs/C0-M4-Nodes32-ADD-L4H16D384-DeBERTa/model_config.yaml)，按本目录配置调整模型尺寸和 dropout。两条交接路径参考 [原循环模型](../../experiments/model.py)，字段嵌入与读出适配此任务。
- [corruption.py](corruption.py) 对两条通道生成相同的替换计划。连续整槽替换参考[原扰动训练](../../tools/c_corruption_pilot/train.py)，此处的同批供体选择适配分层图。
- [run.py](run.py) 训练、配对评估和保存结果。[test_loop_grid.py](test_loop_grid.py) 检查逐轮标签、交接内容、梯度和扰动边界。
