# Insertion Sort v2 训练前审计

审计对象是当前磁盘上的 Insertion Sort 代码和 `A_seed42/last.pt`。用户给出的根目录 ` /nfs-data/sdd/cuiyuehan/loop_self_correction/new` 已经不存在。checkpoint、A1–A4 测试集和训练入口都在：

`algorithmic-generalization-transformer-architectures/insertion_sort/`

本次只在该任务的 `v2/`、`runs/insertion_sort_v2/`、`logs/insertion_sort_v2/`、`reports/insertion_sort_v2/` 下新增文件。没有改 BFS/DFS，没有改 `train_insertion.py`，没有改 A1–A4 的报告和 `test_data/`。

## Checkpoint

文件：`runs/insertion_sort_v1/A_seed42/last.pt`

| 项 | 结果 |
|---|---|
| 大小 | 8577996 字节 |
| SHA256 | `b467f5b7f580dea9533281831ce992d8f159163a245dc4e5ed37c0f9e3307468` |
| 键 | 只有 `model`、`group`、`seed` |
| group / seed | `A` / `42` |
| 参数量 | 2140544 |
| optimizer / scheduler / epoch / global_step | 都没有 |

因此不能从历史优化器状态续训，也不能把计数器接到 epoch 91。新实验从这些权重初始化，epoch 和 global_step 都从 0 开始，使用新的 AdamW。

`runs/insertion_sort_v1/A_seed42/console.log` 最后一条训练打印是 `{"epoch": 91, "loss": 0.37318487309982434}`。源码里只有 `ep % 10 == 0` 才打印，打印值是 `ep + 1`，所以 91 是第 90 个 0-based epoch 的日志，不是“训练停在 91”。保存发生在训练循环之后；随后原来的 `evaluate` 在 n=32 的第二步崩溃，报错是 `stack` 收到 `[16, 32]` 和 `[16, 128]`。traceback 指向当时的 `new/experiments/train_insertion.py`，行号和现在的 `insertion_sort/train_insertion.py` 差几行，但崩溃点同样是把 128 维的 `i` 和长度为 32 的 `key` 拼在一起。`last.pt` 是这次崩溃前已经写好的权重，里面没有 epoch 字段。

## 模型

`train_insertion.py` 的 `Model`：NoPE Transformer，hidden 256，2 层，16 头，最大位置 128。输入特征是 `key, pos, i, j, predecessor 对角线, 常数 1`。前驱通过 `p @ base` 聚合。`pred_head` 的 logits 在 `step` 里切到 `n`。`i_head` / `j_head` 输出 128 维，再对节点维取均值，得到图级分布。

`Model.initial` 把前驱设成单位阵，`i=j` 在位置 0，Hidden 为 0。这不是 CLRS hint 0。CLRS hint 0 的前驱是 `probing.array(arange)`，即 `[0, 0, 1, ..., n-2]`。`teacher_state(b, 0)` 才是这个初态，并且 Hidden 为 0。

## 数据

`dataset()` 调用 `clrs.build_sampler('insertion_sort', num_samples=count, seed=seed, length=length)`，再 `Sampler.next(batch)`。历史审计已经确认 `next` 是有放回抽样，所以 50000 条记录不是 50000 个不同输入。

历史 A 组训练调用是 `dataset(32, seed+710003, 50000, 32)`。seed 42 对应数据种子 **710045**，长度只有 32，batch 32，100 个 epoch。优化器是 AdamW，lr 0.001，weight decay 0.01。没有学习率调度，没有梯度裁剪，没有单独的验证集。测试种子 910003 只在训练循环结束后的 `evaluate` 里使用，而那次 evaluate 崩溃了。

A1–A4 的固定测试集还在 `reports/insertion_sort_v1/protocol_ablation_v2/test_data/n{32,64,128}.npz`。`test_manifest.json` 记录 seed **20261124**、每长度 1024 条。n32/n64/n128 的唯一样本数分别是 646、629、665。该目录只读，不进入训练或 best checkpoint 的选择。

原始代码没有验证集。v2 增加一个只用于 `best.pt` 的验证划分：n=32，seed **810045**，256 条。它不替代测试集。三个种子 710045、810045、20261124 互不相同。有放回造成的训练内部重复是原协议的一部分，予以保留。跨种子的逐条碰撞在正式数据生成时再核，本文件不把它写成已经为 0。

## 监督

`loss_fn` 是三项之和：前驱交叉熵（logits 已经是 `[B, n, n]`）、`i` 的 128 类交叉熵、`j` 的 128 类交叉熵。目标来自 hint `t+1`。没有最终排序损失，也没有链合法性损失。v2 不新增损失，只把这三项分开记录；总和与 `loss_fn` 用 `allclose` 对齐。

完整算法状态是 `(pred, i, j)`。只对前驱并不等于状态正确。Hidden 不是算法状态。

## C 组能不能直接当自由递归训练

`train_loss` 里，A/B 每步用 `teacher_state` 覆盖输入，步后再覆盖一次。C 组不覆盖，下一步是 `encode(pl, il, jl, z)`。

C 组确实会把模型预测写回下一步，但和这次要的协议不一致，而且按现有形状走不通：

1. 起点是 `Model.initial` 的单位阵前驱，不是 CLRS hint 0。
2. `encode` 返回的第四项是编码器输出 `z`，下一步会把它加回去。这是 Hidden Carry，不是每步清零。
3. C 组不做 straight-through，反馈是 softmax。A/B 才做 straight-through。
4. `i/j` 的 softmax 在 128 维上。下一步只有当前驱矩阵已经是 `n` 宽时才不会去切 `i/j`。于是 `stack` 把 `[B, n]` 的 `key` 和 `[B, 128]` 的 `i` 拼在一起，也就是 console.log 里的那个错误。A 组训练看不出来，是因为 A 组下一步用的是 hint，不是 `encode` 的结果。

所以 v2 复用 `Model.step`、`Model.encode` 的 A 组 straight-through、`teacher_state` 和 `loss_fn`，不复用 C 组的整段 `train_loss`。

## 反馈和梯度

A 组 `encode` 的前向值是 argmax 的 one-hot，反向把梯度送回 softmax。这就是 straight-through，不是“argmax 之后梯度被切断”。

v2 的自由反馈在调用 `encode` 之前把 `i/j` logits 切到 `n`，与 A1–A4 的 `fixed_encode` 相同。切掉的位置不能被选中。切之前 `argmax >= n` 的比例单独记录。不用教师状态填回这些位置，也不把下标 clamp 到别的节点上。

算法状态是切完之后的 one-hot `pred/i/j`。Neural Hidden 在写回之前换成 0。清零的是 Hidden，不是 `pred/i/j`。全 0 Hidden 使下一步的 `hidden_in` 看不到上一轮的 `z`。

CPU smoke 在不切断反馈的情况下，用第二步的损失反传，`pred_head.weight` 的梯度绝对值之和大于 0，`hidden_in.weight` 的梯度为 0。straight-through 本身能跨过这一步。

随后用 5 个 update、16 条 n=32 样本做了不切断反馈的试跑。A-SS-Rollout 在反馈概率升到 1 时，梯度范数从 1e4 升到 1e18，再下一步变成无穷大。损失数值仍是有限的。记录在 `reports/insertion_sort_v2/trial_bptt_explosion/`。因此正式训练把写回的 `pred/i/j` detach：前向仍是 hard one-hot，每一步都有监督，梯度不穿过状态反馈。这不是新的损失项。

切断之后重跑了同样的 5 个 update。A-SS-Rollout 在概率为 1 的两步上，教师重新注入次数是 0，模型反馈比例是 1，梯度范数是 365.6 和 164.0，都有限。Hidden 违规次数是 0。两组的第一步损失都是 0.5578276515007019，梯度范数都是 9.123250961303711，说明初始化权重和第一步教师批次一致。这次试跑在 `runs/insertion_sort_v2/_trial/`，只有 16 条样本，不是正式结果。

非法前驱链用和评测相同的 `order_from_predecessor` 判断：唯一自环根、入度不超过 1、能覆盖全部节点。链非法时不停止、不替换成教师，只记录第一次失败的步数作为有效 rollout 长度，后面的损失仍按模型自己的状态计算。

## 两个实验

两者都从同一份 `A_seed42` 权重新建 AdamW。控制组 A-TF-Continue 每步输入 `teacher_state`，Hidden 为 0，损失对齐 hint `t+1`。它应与 `train_loss` 在 eval 模式下数值一致，smoke 会断言这一点。

A-SS-Rollout 的模型反馈概率按 optimizer update 计算，分母是正式预算的更新数：

- 前 10%：概率 0，等价于教师强制。
- 接着 60%：概率从 0 线性升到 1。每个图、每一步用一个独立的均匀随机数和该概率比较。随机数来自单独的 CPU `Generator`，种子 420017，不跟 dropout 共用。
- 最后 30%：概率为 1。代码在这条分支里只写回模型状态，并断言教师重新注入次数为 0。起点仍然是 CLRS hint 0，这是初始状态，不是中途重新锚定。

正式预算与历史 A 组相同：100 epoch，50000 条 n=32 记录，batch 32。`best.pt` 只看验证集上的自由递归（CLRS 初态、Hidden 清零），排序键是排序成功率、精确序列、完整状态、对齐 hint 的前驱准确率。测试集不参与。

历史 A4 的排序成功率是 0。新实验的成功与否只看同一测试集上的排序成功率，不看训练 loss，也不看单步前驱准确率。
