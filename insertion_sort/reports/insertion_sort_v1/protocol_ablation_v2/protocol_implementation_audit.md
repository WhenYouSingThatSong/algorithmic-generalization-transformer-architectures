# Insertion Sort 协议实现审计

审计对象是现有源码和一次实际张量对照，不是变量名推断。对照脚本在 CPU 上调用 `Model.initial`、`teacher_state(batch, 0)` 和 `Model.step`，输入为 `dataset(8, 20261124, 4, 4)` 的一个 batch。CLRS 版本为 2.0.3，源码位于 `/data/cuiyuehan/project/loop_self_correction/clrs`。

本次四组实验可以按定义实现。没有用其他实验代替。

## 1. 代码位置

| 角色 | 文件 | 实际行为 |
|---|---|---|
| 训练 | `insertion_sort/train_insertion.py` 的 `train_loss` | A 组每步用 `teacher_state` 覆盖状态，Hidden 为零 |
| 原评测 | 同文件 `evaluate` | 从 `Model.initial` 开始，把 `encode` 的结果写回下一轮 |
| 修复后的主评测 | `eval_recovery/evaluate_existing.py` 的 `rollout` / `fixed_encode` | 与原评测相同的初态和 Hidden 传递，只把 i/j 的合法类别限制到 `0..n-1` |
| 诊断 | `eval_recovery/diagnose_feedback.py` | 教师逐步输入，以及 CLRS 初态加 Hidden 传递或清零。它不是本次四组实验 |
| CLRS 任务 | `clrs/_src/algorithms/sorting.py` 的 `insertion_sort` | 探针定义初态和每步 hint |
| 前驱编码 | `clrs/_src/probing.py` 的 `array` | 把位置数组编成“每个原始元素的前驱身份” |
| checkpoint | `runs/insertion_sort_v1/A_seed42/last.pt` | 只含 `model`、`group='A'`、`seed=42` |

训练在 100 个 epoch 的循环之后才保存 checkpoint，随后原 `evaluate` 在 n=32 的第二轮崩溃（`stack` 收到 `[16,32]` 和 `[16,128]`）。因此 `last.pt` 是训练结束时的权重，不是一次成功的原评测产物。日志最后打印的是 epoch 91，checkpoint 内没有 epoch 字段。

## 2. 状态元组

`Model.step` 和 `Model.initial` 使用的状态是四元组 `(p, i, j, h)`。

| 槽位 | 形状 | 代码中的含义 |
|---|---|---|
| `p` | `[B, n, n]` | 前驱分布。A 组 `encode` 后是 argmax 的 one-hot |
| `i` | `[B, n]` | CLRS 控制标记 `i` 的分布。A 组 encode 后是 one-hot |
| `j` | `[B, n]` | CLRS 控制标记 `j` 的分布。A 组 encode 后是 one-hot |
| `h` | `[B, n, 256]` | 神经网络 Hidden。下一轮通过 `hidden_in` 加到编码器输入上 |

`p/i/j` 是算法状态。`h` 是神经网络 Hidden。两者在代码里分开存放。

节点特征由 `step` 直接读取当前 batch 的原始输入，不从状态元组里取：

```35:37:insertion_sort/train_insertion.py
  base=self.node(torch.stack((b['key'],b['pos'],i,j,p.diagonal(dim1=-2,dim2=-1),torch.ones_like(i)), -1))
  # predecessor aggregation is sequence-state feedback
  x=self.state(torch.cat((base,p@base),-1)) + self.hidden_in(h)
```

每一轮都能看到原始 `key` 和 `pos`。算法状态进入网络的路径是 `i`、`j`、前驱矩阵对角线，以及 `p @ base`。Hidden 只通过 `self.hidden_in(h)` 进入，`hidden_in` 是 `Linear(256, 256, bias=False)`。

## 3. Original 初始算法状态

`Model.initial`：

```26:29:insertion_sort/train_insertion.py
 def initial(self,b):
  z=torch.zeros(b['key'].shape[0],b['key'].shape[1],self.hidden,device=b['key'].device)
  p=torch.eye(b['key'].shape[1],device=b['key'].device)[None].expand(b['key'].shape[0],-1,-1)
  i=torch.zeros_like(b['key']);i[:,0]=1;j=i.clone();return p,i,j,z
```

实测 n=8 的 argmax：

| 字段 | 值 |
|---|---|
| 前驱 `p.argmax(-1)` | `[0, 1, 2, 3, 4, 5, 6, 7]`，每个元素指向自己 |
| `i` | 下标 0 为 1，其余为 0 |
| `j` | 与 `i` 相同，下标 0 为 1 |
| `h` | 全 0，形状 `[B, n, 256]` |

这个初态不读取样本的 hint。所有样本的初始前驱都是单位阵。原评测 `evaluate` 和 `evaluate_existing.rollout` 都从这里开始。

## 4. CLRS 初始算法状态

`insertion_sort` 在外层循环之前推入的第一个 hint 是：

```58:65:../../../../../data/cuiyuehan/project/loop_self_correction/clrs/clrs/_src/algorithms/sorting.py
  probing.push(
      probes,
      specs.Stage.HINT,
      next_probe={
          'pred_h': probing.array(np.copy(A_pos)),
          'i': probing.mask_one(0, A.shape[0]),
          'j': probing.mask_one(0, A.shape[0])
      })
```

此时 `A_pos = arange(n)`。`probing.array` 先令 `probe = arange(n)`，再对 `i=1..n-1` 执行 `probe[A_pos[i]] = A_pos[i-1]`，所以 `pred_h = [0, 0, 1, 2, ..., n-2]`。`i` 和 `j` 都是位置 0 的 one-hot。这个前驱与输入数值无关，batch 内每个样本相同。

训练侧 `teacher_state(batch, 0, model)` 把 hint 0 编成模型状态：前驱 one-hot、原始 `i`/`j` 掩码，以及全 0 Hidden。

```56:57:insertion_sort/train_insertion.py
def teacher_state(b,t,m):
 y,yi,yj=teacher(b,t);return F.one_hot(y,b['key'].shape[1]).float(),yi,yj,torch.zeros(b['key'].shape[0],b['key'].shape[1],m.hidden,device=b['key'].device)
```

实测 n=8：CLRS 前驱为 `[0, 0, 1, 2, 3, 4, 5, 6]`。`i`、`j`、`h` 与 `Model.initial` 逐元素相等（最大绝对差 0）。

## 5. 两个初态的字段差异

| 字段 | Original | CLRS hint 0 | 是否不同 |
|---|---|---|---|
| 前驱 | 单位阵，`pred[v]=v` | `pred[0]=0`，`pred[v]=v-1`（v>0） | 不同。n=8 的 32 个元素里有 28 个不同，都在位置 1..7 |
| `i` | 位置 0 的 one-hot | hint 0 的 `mask_one(0)` | 相同 |
| `j` | 位置 0 的 one-hot | hint 0 的 `mask_one(0)` | 相同 |
| Hidden `h` | 全 0 | `teacher_state` 写的全 0 | 相同 |
| `key` / `pos` | 样本输入，不是状态元组的一部分 | 同左 | 两组共用 |

因此 “改为 CLRS 初态” 只替换前驱矩阵。不能顺便改 Hidden，也不能改 `i/j`。CLRS 初态来自 hint 0，自由递归的后续轮次不再读取教师 hint。

Hint 的时间维在 batch 里是第 0 维：`pred/i/j` 的形状为 `[n, B, n]`。`pred[n-1]` 与输出 `out` 在实测中相等。最终排序目标使用这条终止前驱，不用 `np.sort` 重写模型输出。

## 6. Hidden Carry 传递什么

`step` 的返回值是 `(pl, il, jl, (pl, il, jl, z))`，其中 `z = self.enc(x)`，形状 `[B, n, 256]`。

```39:45:insertion_sort/train_insertion.py
  pl=self.pred_head(z)[...,:n]; il=self.i_head(z).mean(1); jl=self.j_head(z).mean(1)
  return pl,il,jl,(pl,il,jl,z)
 def encode(self,pl,il,jl,z):
  p=pl.softmax(-1);i=il.softmax(-1);j=jl.softmax(-1)
  if self.group in ('A','B'):
   p=p+(F.one_hot(p.argmax(-1),p.shape[-1]).float()-p).detach();i=i+(F.one_hot(i.argmax(-1),i.shape[-1]).float()-i).detach();j=j+(F.one_hot(j.argmax(-1),j.shape[-1]).float()-j).detach()
  return p,i,j,z
```

Carry 写回下一轮的 Hidden 是编码器输出 `z`，不是 `hidden_in(h)`，也不是前驱矩阵。下一轮 `step` 计算 `x + hidden_in(z)`。

原评测就是这条路径：

```66:67:insertion_sort/train_insertion.py
  st=m.initial(b);steps=max(1,int(b['lengths'].max())-1)
  for t in range(steps):pl,il,jl,st=m.step(b,st); st=m.encode(pl,il,jl,st[3])
```

A1/A2 保留它。第一轮送入的 Hidden 仍是初态里的 0；从第二轮起送入上一轮的 `z`。

## 7. Hidden Reset 重置什么

Reset 只在调用 `step` 之前把四元组的第 4 项换成同形状的全 0。`p/i/j` 仍是上一轮 `fixed_encode` 的结果。

不会做的事：

- 不调用 `Model.initial` 重开排序。
- 不调用 `teacher_state`，不用真实 hint 替换上一轮预测。
- 不把 `key`/`pos` 清掉。原始输入本来就在每轮前向里。
- 不修改 `hidden_in` 的权重。

训练时 A 组每次 `teacher_state` 都写全 0 Hidden，所以 Reset 与训练时的 Hidden 条件一致，Carry 与训练不一致。这是协议差异，不是本次要改的模型结构。

## 8. 算法状态如何更新

每一轮模型步：

1. 用当前 `(p, i, j, h)` 和原始 `key/pos` 前向，得到前驱 logits `[B, n, n]`、i/j logits `[B, 128]`、新 Hidden `z`。
2. `fixed_encode` 在 softmax 之前把 i/j logits 切到 `[:, :n]`。前驱头在 `step` 里已经是 `[..., :n]`。A 组再做硬 argmax one-hot。
3. 新的算法状态是这个硬解码。新的 Hidden 槽是 `z`。Carry 保留 `z`，Reset 在下一轮前向之前把槽清零。
4. 记录的 loop 0 是初始算法状态，还没有前向。loop `t` 是第 `t` 次自由递归之后的解码状态。

主循环数与原评测一致：`n-1` 次模型步，对齐 n 个 hint 的 `n-1` 次转移。另记录 8 个额外循环，不用于挑选最好的轮次。主指标取 loop `n-1`。

非法前驱链只由 `order_from_predecessor` 判定：唯一自环根、入度不超过 1、从根走出的路径恰好覆盖 n 个节点。判定失败时不排序、不匹配、不修补。

## 9. 训练和四种推理协议

A 组 `train_loss` 在每步前执行 `state = teacher_state(batch, t)`，监督目标是 hint `t+1`，然后再把状态设成该教师状态。Hidden 每步为 0。模型没有在非零 Hidden 或自身预测状态上训练。

| 实验 | 初始 `p/i/j` | 后续 `p/i/j` | 送入 `step` 的 `h` |
|---|---|---|---|
| A1 Original + Carry | `Model.initial` | 上一轮硬解码 | 上一轮 `z`，首轮为 0 |
| A2 CLRS + Carry | `teacher_state(batch, 0)` | 上一轮硬解码 | 上一轮 `z`，首轮为 0 |
| A3 Original + Reset | `Model.initial` | 上一轮硬解码 | 每轮全 0 |
| A4 CLRS + Reset | `teacher_state(batch, 0)` | 上一轮硬解码 | 每轮全 0 |

A1 与 A3 的 loop 0 和 loop 1 必须一致，因为首轮 Hidden 本来就是 0。A2 与 A4 同样如此。差异从第二次前向开始。

`diagnose_feedback.py` 里 n=32 的 19.59% 是另一套调用、只报告了终止步，而且历史测试轨迹文件已不在磁盘上。它不作为 A4 结果。

## 10. 历史测试集

`evaluate_existing.py` 使用 `dataset(n, 910003, 1024, 16)`。`Sampler.next(batch_size)` 会在预先生成的 `num_samples` 上有放回抽取，所以 1024 条记录不是 1024 个独立输入。该次评测报告中的 `trajectories_n*.npz` 现在不在仓库里。本次不把重建出来的 seed 910003 样本称作已保存的历史测试集。

四组实验新建一套测试集，种子 `20261124`，同一次生成，四组只读同一份文件。A1 在这套数据上重跑，并与历史主评测分开记录。
