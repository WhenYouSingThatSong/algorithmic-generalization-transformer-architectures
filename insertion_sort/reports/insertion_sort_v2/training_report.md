# A-TF-Continue 与 A-SS-Rollout 训练报告

正式的 100 epoch 配对训练没有启动。8 张 GPU 都在跑别人的任务，利用率约 88%–100%，每张大约还剩 14.5 GiB。本模型的 GPU smoke 能放进 5% 的显存上限，但正式预算是 100 epoch × 1563 次更新 × 两组。在这个占用上开跑会长时间抢同一批卡。训练入口现在会在利用率不低于 50% 时直接退出。

历史 `A_seed42/last.pt` 的 SHA256 在全部检查之后仍是 `b467f5b7f580dea9533281831ce992d8f159163a245dc4e5ed37c0f9e3307468`。正式目录 `runs/insertion_sort_v2/A_TF_Continue_seed42/` 和 `A_SS_Rollout_seed42/` 都还没有创建。

## 已完成的检查

CPU smoke 通过：两份从 `A_seed42` 加载的权重哈希都是 `3cda31d64f1db6d859fe1b37b84d337ca6ad4acf242c8e341c4d9b1c33faca4d`，逐参数相等。教师强制 rollout 的损失与原来的 `train_loss` 一致。C 组原实现在第二步崩溃，错误是 `stack` 收到 `[2, 8]` 和 `[2, 128]`。不切断反馈时，第二步损失能把梯度送到 `pred_head`，`hidden_in` 的梯度为 0。

GPU smoke 在 `cuda:0` 上通过一次自由递归更新，损失有限，教师重新注入次数为 0。显存上限设成该卡的 5%，用完即退出。

不切断反馈的 5 步试跑把 A-SS-Rollout 的梯度范数打到无穷大。记录留在 `trial_bptt_explosion/`。正式代码因此在前向保留 hard one-hot，在写回下一步之前 detach。切断之后的同样 5 步试跑里，全自由递归两步的梯度范数是 365.6 和 164.0，教师重新注入次数是 0，Hidden 没有非零值。

这 5 步只用了 16 条 n=32 样本，保存在 `runs/insertion_sort_v2/_trial/`。checkpoint 含 `model_state_dict`、`optimizer_state_dict`、`scheduler_state_dict`、`epoch=5`、`global_step=5`、随机数状态、采样概率和 rollout 长度 31。它不是正式权重，也不能用来回答排序成功率。

## 试跑损失，不能外推

| update | A-TF-Continue 损失 | A-TF 梯度 | A-SS 阶段 | A-SS 设定概率 | A-SS 实际反馈比例 | A-SS 损失 | A-SS 梯度 |
|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | 0.558 | 9.12 | 教师 | 0 | 0 | 0.558 | 9.12 |
| 2 | 16.45 | 349.6 | 采样 | 0.333 | 0.343 | 26.33 | 267.8 |
| 3 | 2.85 | 63.6 | 采样 | 0.667 | 0.675 | 18.39 | 87.3 |
| 4 | 7.68 | 299.0 | 全自由 | 1 | 1 | 79.21 | 365.6 |
| 5 | 4.69 | 207.7 | 全自由 | 1 | 1 | 46.61 | 164.0 |

两组第一步相同。之后 A-SS 的损失高于教师强制，因为输入换成了模型自己的状态。16 条样本上的验证排序成功率始终是 0，元素位置的条件准确率是 NA。

## 正式预算确定后怎么启动

等至少一张 GPU 的利用率低于 50%，并且空闲显存不少于 12 GiB。不要停别人的进程。在 `algorithmic-generalization-transformer-architectures` 下先跑教师强制组，再跑采样组：

```text
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=<空闲卡> \
  /data2/cuiyuehan/venvs/clrs-new/bin/python insertion_sort/v2/train_a_rollout.py train \
  --experiment A_TF_Continue_seed42 --device cuda:0

JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=<空闲卡> \
  /data2/cuiyuehan/venvs/clrs-new/bin/python insertion_sort/v2/train_a_rollout.py train \
  --experiment A_SS_Rollout_seed42 --device cuda:0
```

两边都是 100 epoch、数据种子 710045、50000 条 n=32、batch 32、AdamW lr 0.001。新的 AdamW 从 epoch 0 开始。验证种子 810045 只负责 `best.pt`。测试集不参与。
