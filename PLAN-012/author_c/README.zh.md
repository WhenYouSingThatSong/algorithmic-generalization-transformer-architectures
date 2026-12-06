# 远端训练 · 四项普通连续 Loop（C）

从仓库根目录运行，需已安装项目依赖与 CUDA 版 PyTorch。每个 `--output` 指向一个新目录。以下命令使用[已确定的四项配置](../tasks.md)。正式训练在远端 H100 上执行。

## 准备数据

Bellman–Ford 使用随仓提供的 CLRS-30 训练、验证和测试数据。FSC 按种子建表。多项式和 KG 使用固定版本的 PAL 和 Kohli 作者代码，先运行一次准备命令。

```bash
python PLAN-012/author_c/prepare.py poly kg
```

## 训练

Bellman–Ford 使用宽 128、1 头的节点 Loop，Adam、batch 32、10,000 步。三个 MR 各自训练 100,000 步，宽 256、2 头、3 层；采用 Fan 的 AdamW 和余弦学习率日程。更新步数按任务分别计算。以下 Bash 循环按顺序运行三个独立任务。

```bash
set -euo pipefail
mkdir -p runs/c17/logs
python -u PLAN-012/author_c/run_graph.py train --task bellman-ford --seed 17 --device cuda \
  --output runs/c17/ford 2>&1 | tee -a runs/c17/logs/ford.log

for task in poly-11 fsc-s16-f8-a100 kg-r8-d8; do
  python -u PLAN-012/beyond_tasks/run.py train --task "$task" --task-source authors --mode mr --training normal \
    --seed 17 --world-seed 42 --device cuda --output "runs/c17/$task" 2>&1 | tee -a "runs/c17/logs/$task.log"
done
```

## 训练记录与断点续训

| 任务 | 默认保存间隔 | 每次验证用相同的题 |
| --- | --- | --- |
| Bellman–Ford | 每 1,000 步和末步 | 全部 32 张 CLRS 验证图。记录前驱正确数／节点数、整图全对数／图数，以及按图数加权的批次损失（每批 16 图）。 |
| 三个 MR | 每 5,000 步和末步 | 长度 6、12、16 各 256 题（8 批 × 32）。每个长度用独立的固定 dev 种子 `31000019 + 长度`。记录最终答案正确数、题数、准确率和交叉熵。长度 16 用于轻度外推，读长度 12 的早期曲线时请结合当时课程上限。 |

每次运行的 `run.json` 记录解析后的训练参数、种子、代码版本、设备和软件环境。`history.json` 按打点记录步数、累计样本数、区间平均训练损失、裁剪前梯度范数的均值与最大值、区间学习率以及训练与验证用时。MR 另记本步实际使用的课程上限、下步上限以及已抽到的最大长度。正式运行按全预算完成，验证使用 dev/val。

`checkpoints/step-00005000.pt` 这类文件可直接交给原有 `eval` 或 MR 的 `probe`。每份同时保留模型、优化器、适用的学习率调度器、采样器和 PyTorch 的 CPU／当前 CUDA 设备随机状态，以及截至该步的指标历史。MR 还保留实际使用的任务转移表。末轮另导出 `model.pt` 用于评估。新训练可用 `--record-every N` 改变打点间隔。

中断后在同一运行目录执行对应的命令，程序读取最近一次完整保存，从下一步继续到原定总步数。若首次打点前中断，从原种子重跑。每个目录只允许一个写入进程；请保留 `run.json` 和 `checkpoints/`。同设备类型、软件版本与数值设置最便于逐步复核。

```bash
set -euo pipefail
python -u PLAN-012/author_c/run_graph.py resume runs/c17/ford --device cuda 2>&1 | tee -a runs/c17/logs/ford.log
# MR 示例，替换成实际中断的任务目录
python -u PLAN-012/beyond_tasks/run.py resume runs/c17/poly-11 --device cuda 2>&1 | tee -a runs/c17/logs/poly-11.log
```

## 干净评估

训练结束后从 `model.pt` 重载。最短路的 `val` 是 16 节点图，`test` 是 64 节点图；模型默认按 checkpoint 的 16 轮运行。MR 的训练长度上限为 12；下例的 16、24 是本项目的长度外推诊断点。选配置用验证集，正式结果另用 `--split test`。

```bash
python PLAN-012/author_c/run_graph.py eval runs/c17/ford/model.pt --split val --device cuda > runs/c17/ford/val.json
for task in poly-11 fsc-s16-f8-a100 kg-r8-d8; do
  python PLAN-012/beyond_tasks/run.py eval "runs/c17/$task/model.pt" --split dev --lengths 3 6 12 16 24 \
    --trajectory --device cuda > "runs/c17/$task/dev-trajectory.json" || exit 1
done
```

三着色的新来源待定。原入口仍通过 `prepare.py coloring` 准备 RUN-CSP 数据，通过 `run_graph.py train --task 3color --steps …` 指定试跑步数。当前作者任务入口仅提供 C。自纠错原型、任务切分、参考文献及与作者配置的差异见[任务说明](../tasks.md)。CLRS 数据可在安装 dm-clrs 的环境中用[导出脚本](export_clrs.py)重建。
