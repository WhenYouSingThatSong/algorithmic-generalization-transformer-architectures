# 带权单源最短路与图着色

这两项 PLAN-012 候选任务有独立的训练与评估入口。每份 checkpoint 可以在固定权重下单独改变图规模、推理轮数，图着色还可改变边密度与线索比例。默认评估在干净图上自由运行。

## 运行

在仓库根目录使用现有的 `looped-repro` Python 环境。以下示例的短训练用于验收运行入口。

```powershell
python PLAN-012/graph_tasks/run.py train --task path --steps 3 --output PLAN-012/graph_tasks/runs/path-demo
python PLAN-012/graph_tasks/run.py eval PLAN-012/graph_tasks/runs/path-demo/model.pt --size 6 --rounds 12 --split dev

python PLAN-012/graph_tasks/run.py train --task coloring --channel discrete --training self_correction --steps 3 --output PLAN-012/graph_tasks/runs/color-demo
python PLAN-012/graph_tasks/run.py eval PLAN-012/graph_tasks/runs/color-demo/model.pt --size 10 --rounds 8 --clue-fraction 0.1 --split dev
python PLAN-012/graph_tasks/run.py eval PLAN-012/graph_tasks/runs/color-demo/model.pt --size 16 --rounds 2 --probe local-color
python -m unittest discover -s PLAN-012 -p "test_*.py" -v
```

`--channel discrete|continuous` 与 `--training normal|self_correction` 选定一格。默认连续、普通训练。两份可复制的完整配置为 [path.yaml](configs/path.yaml) 和 [coloring.yaml](configs/coloring.yaml)。用 `--config PATH` 代替 `--task` 读取自定义配置。训练和评估命令都接受 `--size`、`--rounds`、`--device`。着色评估可覆盖 `--edge-probability` 和 `--clue-fraction`。线索比例取值为 `[0, 1)`，实际线索数为节点数乘以比例后向下取整。固定规模、边密度、split 与批量设置时，仅改变线索比例会在同一批底图上增减提示。`--output` 需要新的目录，保存配置和权重到 `model.pt`，训练摘要和 ID 评估到 `metrics.json`。

训练在每次优化器更新前检查全模型梯度的 L2 范数，遇到非有限值时报告步号并停止。训练摘要记录末步 `last_grad_norm` 和全程 `max_grad_norm`。该检查仅读取梯度。`train.runtime` 记录 PyTorch 版本、设备、CPU 线程数和确定性算法开关，供核对同种子复跑的环境。

训练图按种子在线生成。评估的 `id/dev/test` 是三个独立设定种子的图流，规模、难度由调用者指定；选 `test` 本身不会改变规模。相同 split、规模、生成参数和批量设置会重现同一批题，推理轮数可以独立改变。开发建议使用 `dev`，正式外推条件冻结后再使用 `test`。

## 两项任务

**带权单源最短路**使用边长为 `size` 的无障碍方格，边沿上下左右双向连通，同一无向边两侧的正整数权重相同。每图随机选一个源点，它始终为 0，其余点从无穷大开始。第 t 轮的参考值是所有至多用 t 条边的路径中的最短距离，按同步 Bellman–Ford 计算。达到固定点后的参考值为最终最短距离。训练在所有轮的非源节点上做距离分类。神经网络自行预测新距离，允许上调或下调。单测使用独立 Dijkstra 核对最终距离。

词表在建模时固定。`max_distance` 是最大有限标签，下一号表示无穷大。网格存在一条至多含 `2 × (size−1)` 条边的曼哈顿路径，因此要求 `max_distance ≥ 2 × (size−1) × edge_max`。超界规模会明确报错。默认边权 1–3、最大距离 63，支持边长 2–11。更大尺度需在训练前设定足够大的值域。距离按类别学习，支持某个编号不代表训练中学过它。

**图着色**生成连通、保证可 k 着色的无向简单图。生成器内部先选一份颜色数量近似平衡的着色，随机打乱节点编号和颜色编号，在不同颜色间建一棵生成树，并按 `edge_probability` 加边。`size` 是顶点数，`clue_fraction` 控制公开且固定颜色的节点比例；其余节点以 UNKNOWN 开始。每个节点另有一个与隐藏着色独立的随机优先值，用于打破局部对称。完整生成着色仅用于构造图和已知解探针。模型只能看到图、公开线索和优先值。

每轮训练都计算相邻节点独立按预测概率取色时的同色概率，对至少有一个自由端点的边求平均，再对轮次求平均。公开线索在损失与交接中始终固定。任一满足全部边约束和线索的着色都算合法。此生成器评估的是可满足的带线索着色，可通过配置将线索比例设为零。

## 同一份权重怎样处理不同图

每个顶点对应一个槽，每轮用同一个图局部 Transformer block 更新所有槽。查询来自顶点自身，键和值来自自己与实际邻居；邻居消息带边权嵌入。采用独立于节点总数的共享投影，双向读取，无按节点编号学习的嵌入。每轮的消息传播范围是一跳。这一选择给出了邻接关系，适合研究如何使用和交接邻居信息；用它衡量寻址能力时，应注明候选邻居已经由图提供。

离散通道对当前预测取 argmax 再嵌入；连续通道传隐藏向量，可用 `model.continuous_gradient: full|detach` 控制跨轮梯度。源点或颜色线索每轮都固定。此设计参考模 23 DAG 的显式读出和按轮推进、分层 min-plus DAG 的两条交接路径。整槽写入替换复用了 [Swap](../loop_grid/corruption.py)。

## 实际注入什么错误

自纠错训练在每批选择一个非末轮的交接边界。每张图以 `swap_probability` 的概率请求替换一个均匀抽样的自由节点。可通过 `swap_after_round` 指定从 1 开始的固定边界；默认随机。供体来自同批另一张图、同轮同地址的自由节点，使用模型实际读出的值。

- 最短路要求接收槽当前读对，同步标签与换入值不同。
- 图着色要求接收槽原来没有入射冲突，换入颜色后与至少一个邻居同色。只替换一个槽，因此允许明确归因到该次改色。
- 离散版换符号，连续版换整份写入向量，并截断供体梯度。图结构、线索与其他位置仍属于接收图。跨图供体可能携带上下文差异。找不到合格供体时跳过，因此输出同时记录 `requested` 和 `applied`。训练早期两者可能相差很大。

干净评估无需供体。`eval --probe swap` 在完全相同的实例上附加一次带替换的运行，报告实际施加的次数及下一轮和末轮恢复的数量。

**评估扰动由评估命令决定。** 对任何训练方式的 checkpoint，`--probe swap` 默认使用 `semantic_swap`、请求概率 0.5、随机非末轮边界、异图同槽供体和 `error_mode=any`。供体自身读对为可选条件。评估时可用 `--swap-mode`、`--swap-probability`、`--after-round`、`--require-clean-donor` 和 `--cross-slot-pool` 显式覆盖。例如 `--probe swap --swap-mode gaussian_noise --noise-scale 0.2` 在连续通道施加按槽范数缩放的高斯噪声。若重做旧版测量，需把原 checkpoint 使用的非默认扰动参数显式传回。图着色只接受 `--error-mode any`。

JSON 的 `evaluation.probe` 和 `evaluation.perturbation` 标明本次探针、实际扰动种类和适用参数；`interventions` 记录单模型交换的实际剂量。C/D 同分母的语义错误比较使用 `--probe paired-swap --compare 另一份权重`，读取 `coverage.common` 和 `cohort=common` 的轨迹；着色三臂实验使用 `natural-color`。

### 自然轨迹上的配对比较

```powershell
python PLAN-012/graph_tasks/run.py eval tmp/color-c/model.pt --compare tmp/color-d/model.pt --probe natural-color --after-round 3 --split dev
python PLAN-012/graph_tasks/run.py eval tmp/path-c/model.pt --compare tmp/path-d/model.pt --probe paired-swap --error-mode below_optimal --split dev
python PLAN-012/graph_tasks/run.py eval tmp/path-d/model.pt --probe swap --size 6 --rounds 12 --min-frequency 10 --split dev
```

`natural-color` 从整图已合法的自然运行取状态，供体同样来自合法图。对预先抽出的同一自由节点做三臂比较。原样续算提供基准，另两臂分别换入读作另一合法色、或冲突色的整槽状态。只有两种供体均存在，该图才进入配对分母。`paired-swap` 则在普通训练注错规则下比较原样续算和语义错误。两个指标的覆盖条件不同。指定第二份权重时，`common` 要求两模型在同图、同轮、同节点读出相同旧值，且存在同一供体图、同一槽位、同一新值。各模型始终使用自身向量。覆盖为零时没有该组的恢复轨迹。

训练可选 `--cross-slot-pool`（同批异图任意自由槽）、`--require-clean-donor`、`--error-mode`（仅最短路）、`--swap-mode same_readout_swap|gaussian_noise`。高斯扰动使用连续槽的范数设定尺度，剂量另记实际改变读出的次数。模型默认每轮一层、宽 64，可用 `--layers`、`--width` 改变。不同层数会改变单轮邻域范围。

## 怎么读逐轮结果

| 任务 | 主要口径 |
| --- | --- |
| 最短路 | `step_accuracy` 对照本轮同步真值。`finite_step_accuracy` 与 `infinity_step_accuracy` 按本轮真值拆开非源点，两组都提供正确数和分母，空分母记为 `null`。`final_distance_accuracy` 对照最终距离，`oracle_final_distance_fraction` 给出参考算法达到最终距离的比例。`update_accuracy` 单看本应更新的位置，`update_accuracy_given_correct_inputs` 进一步要求前一轮自身及所有邻居读对。 |
| 自然错误 | `first_readout_error_graphs` 统计第一次出现非源槽读错的图数。`threatened` 统计对模型收到的符号状态执行一次标准松弛就会偏离本轮真值的位置，并报告这些位置实际有多少读对。这些是读出轨迹诊断，不能单独给出因果归因。`final_distance_above_id_bound` 单列最终距离超过训练网格理论上界的位置。 |
| 图着色 | `conflict_free_graph_rate` 是当轮解出整张图的比例。冲突边率、冲突顶点率和每图平均冲突边数衡量剩余错误的范围。评价接受所有满足线索与边约束的着色。 |

`completion.clean` 按整图跟踪从第 1 轮到推理预算末轮的读出。最短路须全图达到最终距离，着色须满足全部约束。`by_graph` 按批次及批内采样顺序记录每图首次解出和此后首次失效的轮次，未观察到记为 `null`。`first_solved_counts` 依次给出第 1 至末轮首次解出的图数，`never_solved_rate` 的分母是全部图。`loss_rate_after_solving` 的分母是首次解出后至少还能观察一轮的图数（`observed_after_first_solve`），分子是其中后来曾失效的图数，重新解出的图也计入一次失效。空分母记为 `null`。`--probe swap` 另给同题同顺序的 `completion.swapped`，统计每轮写入后的读出，替换发生在两次读出之间。

图着色的 `--probe local-color` 单独考察从合法半成品续算。它在同一底图上构造三个起点：完好的合法着色、把一个自由节点改成与邻居冲突的颜色、在可行时把同一节点改成另一个合法颜色。对可配对实例优先选择两种替换都能构造的节点。只存在造错机会的图仍纳入冲突诊断。`eligible_graphs` 是各分支分母，`paired_*` 是三分支同一子集上的计数。按轮报告局部是否合法、是否保留该颜色及全图有多少顶点被改写。即使使用连续通道，探针的起点也是明确给定并重新嵌入的符号着色，干净主评估则从公开线索和 UNKNOWN 自由运行。

最短路的 `graph_solved_rate` 每轮对照整图最终距离。每个非源节点按最终标签是否在训练图理论界内、在实际训练监督中是否至少出现 `--min-frequency` 次分别分组；整图只有在全部自由节点满足该条件时才进入对应组。旧 checkpoint 缺少频次时，输出训练直方图为 `null`。带替换的评估在 `regional_errors` 中按距干预边界的轮数记录受损点、一跳自由邻居和其余自由点相对干净轨迹的新增错误及消失错误。降低测试 `--edge-max` 会改变边权分布；原训练距离界和模型嵌入仍取自 checkpoint。
