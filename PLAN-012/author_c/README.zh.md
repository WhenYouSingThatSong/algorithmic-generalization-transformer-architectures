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
python PLAN-012/author_c/run_graph.py train --task bellman-ford --seed 17 --device cuda --output runs/c17/ford

for task in poly-11 fsc-s16-f8-a100 kg-r8-d8; do
  python PLAN-012/beyond_tasks/run.py train --task "$task" --task-source authors --mode mr --training normal \
    --seed 17 --world-seed 42 --device cuda --output "runs/c17/$task" || exit 1
done
```

## 干净评估

训练结束后从 `model.pt` 重载。最短路的 `val` 是 16 节点图，`test` 是 64 节点图；模型默认按 checkpoint 的 16 轮运行。MR 的训练长度上限为 12；下例的 16、24 是本项目的长度外推诊断点。选配置用验证集，正式结果另用 `--split test`。

```bash
python PLAN-012/author_c/run_graph.py eval runs/c17/ford/model.pt --split val --device cuda
for task in poly-11 fsc-s16-f8-a100 kg-r8-d8; do
  python PLAN-012/beyond_tasks/run.py eval "runs/c17/$task/model.pt" --split dev --lengths 3 6 12 16 24 --trajectory --device cuda || exit 1
done
```

三着色的新来源待定。原入口仍通过 `prepare.py coloring` 准备 RUN-CSP 数据，通过 `run_graph.py train --task 3color --steps …` 指定试跑步数。当前作者任务入口仅提供 C。自纠错原型、任务切分、参考文献及与作者配置的差异见[任务说明](../tasks.md)。CLRS 数据可在安装 dm-clrs 的环境中用[导出脚本](export_clrs.py)重建。
