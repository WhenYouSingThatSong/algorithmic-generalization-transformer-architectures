# 远端训练 · 四项连续 Loop 的 C/D 配对

从仓库根目录运行，需已安装项目依赖与 CUDA 版 PyTorch。每个 `--output` 指向一个新目录。以下命令使用[已确定的四项配置](../tasks.md)。正式训练在远端 H100 上执行。

## 准备数据

Bellman–Ford 使用随仓提供的 CLRS-30 训练、验证和测试数据。FSC 按种子建表。多项式和 KG 使用固定版本的 PAL 和 Kohli 作者代码，先运行一次准备命令。

```bash
python PLAN-012/author_c/prepare.py poly kg
```

## 训练

每项任务的 C 与 D 各跑训练种子 **17、18、19**，共 **24** 组。两臂独立从对应种子的相同初始化开始，使用相同训练抽样、损失、验证题和预算。Bellman–Ford 每组 10,000 步，三个 MR 每组 100,000 步，MR 的 `--world-seed` 固定为 42。D 自第一个更新步起允许注错，使用单独的随机数生成器。[四项 D 的配对和监督](../tasks.md#正式四项-d-的注错与监督)

服务器执行者先核对已有队列（含已启动的串行脚本后续覆盖的任务）、作业号和输出目录。已启动或已排队的 C 沿用原作业，已完成的计入总数。确认中断才对原目录执行 `resume`。在新工作树准备 D，将 `RUN_ROOT` 指向同一份远端输出根目录，保留运行中任务的工作树。可用以下函数提交单项。

```bash
set -euo pipefail
RUN_ROOT=${RUN_ROOT:-runs}
train_one() {
  local arm=$1 seed=$2 task=$3 name=$3 regime
  case "$arm" in c) regime=normal ;; d) regime=self_correction ;; *) return 2 ;; esac
  local root="$RUN_ROOT/$arm$seed"
  if [[ $task == bellman-ford ]]; then name=ford; fi
  if [[ -e "$root/$name" ]]; then
    echo "已有目录，跳过新建。请核对任务状态：$root/$name"
    return 0
  fi
  mkdir -p "$root/logs"
  if [[ $task == bellman-ford ]]; then
    python -u PLAN-012/author_c/run_graph.py train --task "$task" --training "$regime" --seed "$seed" --device cuda \
      --output "$root/$name" 2>&1 | tee -a "$root/logs/$name.log"
  else
    python -u PLAN-012/beyond_tasks/run.py train --task "$task" --task-source authors --mode mr --training "$regime" \
      --seed "$seed" --world-seed 42 --device cuda --output "$root/$name" 2>&1 | tee -a "$root/logs/$name.log"
  fi
}
```

完整清单如下。第一段只列出 24 行。在同一 shell 中，将其中**尚未提交且没有运行目录**的行保存到 `pending.tsv`（三列以空格或制表符分隔），再执行第二段。正在运行、已排队和已完成的组合均计入 24 项。不同 GPU 请分派互不重叠的行。

```bash
for seed in 17 18 19; do
  for task in bellman-ford poly-11 fsc-s16-f8-a100 kg-r8-d8; do
    for arm in c d; do printf '%s\t%s\t%s\n' "$arm" "$seed" "$task"; done
  done
done
```

```bash
while read -r arm seed task || [[ -n ${task:-} ]]; do
  [[ -n "$arm" ]] || continue
  task=${task%$'\r'}
  train_one "$arm" "$seed" "$task"
done < pending.tsv
```

## 训练记录与断点续训

| 任务 | 默认保存间隔 | 每次验证用相同的题 |
| --- | --- | --- |
| Bellman–Ford | 每 1,000 步和末步 | 全部 32 张 CLRS 验证图。记录前驱正确数／节点数、整图全对数／图数，以及按图数加权的批次损失（每批 16 图）。 |
| 三个 MR | 每 5,000 步和末步 | 长度 6、12、16 各 256 题（8 批 × 32）。每个长度用独立的固定 dev 种子 `31000019 + 长度`。记录最终答案正确数、题数、准确率和交叉熵。长度 16 用于轻度外推，读长度 12 的早期曲线时请结合当时课程上限。 |

每次运行的 `run.json` 记录解析后的训练参数、种子、代码版本、设备和软件环境。`history.json` 按打点记录步数、累计样本数、区间平均训练损失、裁剪前梯度范数的均值与最大值、区间学习率以及训练与验证用时。MR 另记本步实际使用的课程上限、下步上限以及已抽到的最大长度。正式运行按全预算完成，验证使用 dev/val。

D 的日志每 100 步报告该窗口的样本总数、可注错、请求、有合格供体和实际换入数。各 checkpoint 保留累计、按轮次及按百步窗口的分母。MR 的 `recipient_readout_correct`、`donor_readout_correct`、`readout_different` 以实际交换对数为分母。Bellman–Ford 同时记录实际交换中可达性改变／有限距离改变的次数，以及两端交换前前驱预测正确数。这些是观测项，资格由参考轨迹决定。续训命令对 `c17`、`d17` 等目录通用。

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
set -euo pipefail
for arm_seed in c17 d17 c18 d18 c19 d19; do
  root="${RUN_ROOT:-runs}/$arm_seed"
  python PLAN-012/author_c/run_graph.py eval "$root/ford/model.pt" --split val --device cuda > "$root/ford/val.json"
  python PLAN-012/author_c/run_graph.py eval "$root/ford/model.pt" --split test --device cuda > "$root/ford/test.json"
  for task in poly-11 fsc-s16-f8-a100 kg-r8-d8; do
    python PLAN-012/beyond_tasks/run.py eval "$root/$task/model.pt" --split dev --lengths 3 6 12 16 24 \
      --trajectory --device cuda > "$root/$task/dev-trajectory.json"
    python PLAN-012/beyond_tasks/run.py eval "$root/$task/model.pt" --split test --lengths 3 6 12 16 24 \
      --device cuda > "$root/$task/test.json"
  done
done
```

若要量出某份早期权重对交换的敏感性，可单独拿同一 checkpoint 在固定验证题上跑下列诊断。把路径换成对应 C 或 D 的检查点，保持诊断参数一致。CLRS 的 `paired_swap` 用同一批图做两次前向，记录实际替换点的末轮前驱从对到错、从错到对的次数。MR 的 `probe` 用构造的三终点配对测最终预测去向；其配对与剂量分母见输出。

```bash
python PLAN-012/author_c/run_graph.py eval runs/d17/ford/checkpoints/step-00001000.pt --split val --paired-swap --device cuda
python PLAN-012/beyond_tasks/run.py probe runs/d17/poly-11/checkpoints/step-00005000.pt --length 6 --sites prefix_pos --prefix-step 1 --after-round 1 3 --split dev --device cuda
```

三着色的新来源待定。原入口仍通过 `prepare.py coloring` 准备 RUN-CSP 数据，通过 `run_graph.py train --task 3color --steps …` 指定试跑步数。任务切分、参考文献及与作者配置的差异见[任务说明](../tasks.md)。CLRS 数据可在安装 dm-clrs 的环境中用[导出脚本](export_clrs.py)重建。
