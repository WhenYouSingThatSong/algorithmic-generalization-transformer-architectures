# 五项作者任务的普通连续 Loop（C）

这组入口用于训练 C。C 每轮传隐藏向量，模型可以再次读取题目输入。训练过程不注错，评测使用干净输入。以下命令在仓库根目录、已装项目依赖及支持 CUDA 的 PyTorch 环境中执行。

## 远端启动

先更新 `research/cross-round-information-contract` 分支。Bellman–Ford 的作者任务数据随本目录提供。下面的准备命令下载并按固定 Git blob 校验 PAL 生成器、Kohli 建图源码和 RUN-CSP 的三份原始压缩包。重复运行会复用校验合格的文件。

```bash
python PLAN-012/author_c/prepare.py poly kg coloring
```

每条训练命令独立运行，输出目录必须是新目录。以下是首批 C 的预算示例，步数可在远端自主调整。MR 的 12,000 步是现有实现的默认值。

```bash
python PLAN-012/author_c/run_graph.py train --task bellman-ford --steps 4000 --batch-size 16 --rounds 16 --seed 17 --device cuda --output runs/c17/ford
python PLAN-012/author_c/run_graph.py train --task 3color --steps 1250 --batch-size 64 --rounds 25 --seed 17 --device cuda --output runs/c17/3color

for task in poly-11 fsc-s16-f8-a100 kg-r8-d8; do
  python PLAN-012/beyond_tasks/run.py train --task "$task" --task-source authors --mode mr --training normal --steps 12000 --batch-size 32 --seed 17 --world-seed 42 --device cuda --output "runs/c17/$task" || exit 1
done
```

每次训练完成后从 `model.pt` 重载。在验证集调参，最终测试另行执行。评估时显式记录推理轮数。此处 3-COL 各跑一次并按固定末轮判分。

```bash
python PLAN-012/author_c/run_graph.py eval runs/c17/ford/model.pt --split val --rounds 16 --device cuda
python PLAN-012/author_c/run_graph.py eval runs/c17/3color/model.pt --split val --rounds 25 --device cuda
for task in poly-11 fsc-s16-f8-a100 kg-r8-d8; do
  python PLAN-012/beyond_tasks/run.py eval "runs/c17/$task/model.pt" --split dev --lengths 3 6 12 16 24 --trajectory --device cuda || exit 1
done
```

## 任务、模型与训练数据

| 任务 | 训练数据 | 每轮传递、监督及评分 |
| --- | --- | --- |
| 带权最短路 | CLRS-30 Bellman–Ford 的固定规则。训练 1,000 张 16 节点图，验证 32 张 16 节点图，测试 32 张 64 节点图。抽样种子依次为 1、2、3 | 共享的局部 Graph Transformer 使用实数边权、源点、节点坐标 `i/n` 和上轮隐藏态。每轮解码前驱指针、距离、已到达标记，下一轮只接隐藏态和原图输入。主指标按全部节点统计末轮前驱正确率，另报整图全对率。 |
| 图着色 | RUN-CSP 的 3-COL 正例、无提示。作者的 100 节点训练档含 4,000 张图。选用 100 节点评测档的 1,000 张作 ID 验证，150 节点评测档的 1,000 张作 OOD 测试。 | 共用本项目的图 Loop，所有节点从同一个未知颜色开始，每题一次随机节点优先级用于破除对称。跨轮传完整节点隐藏态。将每条边异色的概率取负对数，对边取均值，再以 0.95 的逐轮折扣求和。末轮给出任意合法着色即可，统计整图零冲突率。 |
| 模多项式 | 直接调用 Meta PAL 的 `Polynomial.generate_fixed_len_data`。首项和乘数均从 1 到 M−1 采样。按长度在线出题。 | MR 接收初始余数和乘数。作者数据中的推导序列用于取标签，模型只看到题面。末轮 EQ 预测余数。 |
| FSC | 按 Beyond 规范生成一套固定函数表。给定表、初始状态和函数序列即可确定终点。作者版与原 PLAN-012 使用同一建表代码。 | 同一 MR，末轮 EQ 预测有限状态。 |
| KG | 调用 Kohli 的原始 `build_atomic` 生成关系事实，用 Beyond 的 100 实体与各预设的关系数、出度。同一张知识图保存在 checkpoint 中。 | 同一 MR，末轮 EQ 预测终点实体。查询由本项目按有效边在线均匀采样，允许重复。Kohli 的原脚本使用离线去重的多跳样本并混入单跳事实，二者训练分布有区别。 |

两项图任务默认宽度 64、4 头、每轮 1 层，共享权重。Bellman–Ford 的原始 hint 序列从初态开始，本模型第一轮监督对齐第一次松弛，数据轨迹结束后使用终态。我们的损失将逐轮前驱交叉熵、可达掩码 BCE、已到达节点的距离 MSE 和末轮前驱交叉熵等权相加。三个 MR 默认宽度 256、2 头、每轮 3 层、只监督末轮。输入长度含起始状态和操作，不含 EQ；长度 12 代表 11 次操作。训练长度上限从 3 开始，每 1,000 步加 1，最高 12。训练与 dev/test 使用独立的查询随机数流，有限题库允许偶然重复；KG 和 FSC 跨集合保持同一套关系或函数。

按上述预算，Bellman–Ford 从固定 1,000 张图有放回抽取 64,000 个训练图次，着色从固定 4,000 张图有放回抽取 80,000 个图次，三个 MR 各在线抽取 384,000 道题。这些数字是训练预算，不是已观测的收敛结果。图任务运行器仅提供 C。三个 MR 使用 `--task-source authors` 选择上述来源；旧 checkpoint、旧任务和既有 D 的入口仍在原目录。

## 来源与核验

- [CLRS 作者生成器和真值](https://github.com/google-deepmind/clrs/tree/876167ac9d) 与[可选的再生成脚本](./export_clrs.py)。`clrs30/*.npz` 存放作者随机图、源点、最终前驱和逐步标签的紧凑导出，权重和距离转为 float32 供训练。可另在安装该提交 dm-clrs 的环境运行 `python PLAN-012/author_c/export_clrs.py <目录>`，用 `--data-dir <目录>` 读取。随仓导出的最后一步在全部图上与独立最短路求解器核对。
- [RUN-CSP 数据与训练任务](https://github.com/toenshoff/RUN-CSP/tree/946a5ac01c)。原始图和按冲突评分沿用作者定义，模型、抽样训练和固定末轮评测由本项目实现。原论文示例从 64 次尝试和多个轮次中择优。
- [PAL](https://github.com/facebookresearch/pal/tree/ea05442d22)、[Kohli 的 KG 生成器](https://github.com/OSU-NLP-Group/Loop-Think-Generalize/tree/bb22b19297) 和 [Beyond 的 MR 与 FSC 定义](https://arxiv.org/html/2609.33144v1)。作者公开的 Beyond 仓库在此次核对版本只有 README。PAL 源码与原许可一起准备。Kohli 的脚本会在 import 时生成整套离线数据，这里仅从校验过的固定版本加载建图函数。
- 代码检查可运行 `python -m unittest discover -s PLAN-012 -p 'test_*.py'`。验收包括实际 CUDA 入口、存盘重载和干净评测；正式训练效果需用远端运行结果判断。
