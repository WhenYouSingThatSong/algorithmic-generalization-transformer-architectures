# H100 执行 · Bellman–Ford C/D 与三个 MR 的 C

从仓库根目录运行，需已安装项目依赖与 CUDA 版 PyTorch。每个 `--output` 指向一个新目录。以下命令使用[已确定的四项配置](../tasks.md)。正式训练在远端 H100 上执行。

## 准备数据

Bellman–Ford 使用随仓提供的 CLRS-30 训练、验证和测试数据。FSC 按种子建表。多项式和 KG 使用固定版本的 PAL 和 Kohli 作者代码，先运行一次准备命令。

```bash
python PLAN-012/author_c/prepare.py poly kg
```

## 训练

先排 Bellman–Ford 的 C/D，各用种子 **17、18、19**，共 **6** 组，每组 10,000 步。同种子的两臂独立从相同初始化开始，共用训练抽样、损失、验证题和预算；D 的注错单独取随机数。随后排三个 MR 各自的 **3 个 C**，共 **9** 组，每组 100,000 步，`--world-seed 42`。三个 MR 的 D 在 C 的探针结果回报后再商定。[实验问题](../README.md#本轮训练顺序与待观察项) · [配置依据](../tasks.md)

服务器执行者先核对已有队列（含已启动的串行脚本后续覆盖的任务）、作业号和输出目录。已启动或已排队的 C 沿用原作业，已完成的计入总数。确认中断才对原目录执行 `resume`。在新工作树准备 D，将 `RUN_ROOT` 指向同一份远端输出根目录，保留运行中任务的工作树。可用以下函数提交单项。

```bash
set -euo pipefail
RUN_ROOT=${RUN_ROOT:-runs}
train_one() {
  local arm=$1 seed=$2 task=$3 name=$3 regime
  case "$arm" in c) regime=normal ;; d) regime=self_correction ;; *) return 2 ;; esac
  if [[ $arm == d && $task != bellman-ford ]]; then
    echo "三个 MR 当前仅排 C，请先回报 C 的探针结果。" >&2
    return 2
  fi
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

本轮清单共 15 行，前 6 行为最短路配对，后 9 行为 MR 的 C。将其中尚未提交且没有运行目录的行保存到 `pending.tsv`（三列以空格或制表符分隔），再执行第二段。不同 GPU 分派互不重叠的行。旧版 24 项清单已撤回，如先前已生成待提交文件，请用此清单重新生成。

```bash
for seed in 17 18 19; do
  for arm in c d; do printf '%s\t%s\tbellman-ford\n' "$arm" "$seed"; done
done
for seed in 17 18 19; do
  for task in poly-11 fsc-s16-f8-a100 kg-r8-d8; do printf 'c\t%s\t%s\n' "$seed" "$task"; done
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

D 每 100 步输出该窗口的原始计数，各 checkpoint 保留累计、按轮次和按窗口的计数。报告 `clean_batches / batches`、每百题受干预题数 `100 × applied / examples`、每百题换入槽数 `100 × applied_slots / examples`。完全干净指该批实际交换数为零。保留 `active/requested/available/applied` 以区分抽签与供体不足。

Bellman–Ford 的实际交换可分为可达性不同（`reach_changed`）、均已达且供体参考距离高于本轮（`finite_above_current`）、均已达且低于本轮（`finite_below_current`）。三项相加为 `applied`。其中低于接收图最终最短距离的次数为 `finite_below_final`，它是 `finite_below_current` 的子集。例：接收点当前为 12、终值为 7，换入 9 只计低于本轮，换入 4 还计低于终值。这些是参考轨迹上的方向；另列的两端前驱读出命中数衡量交换前的模型预测。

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
done
for arm_seed in c17 c18 c19; do
  root="${RUN_ROOT:-runs}/$arm_seed"
  for task in poly-11 fsc-s16-f8-a100 kg-r8-d8; do
    python PLAN-012/beyond_tasks/run.py eval "$root/$task/model.pt" --split dev --lengths 3 6 12 16 24 \
      --trajectory --device cuda > "$root/$task/dev-trajectory.json"
    python PLAN-012/beyond_tasks/run.py eval "$root/$task/model.pt" --split test --lengths 3 6 12 16 24 \
      --device cuda > "$root/$task/test.json"
  done
done
```

## 在三个 MR 的 C 上验证交接位点

每项先从中间 C checkpoint 在固定 dev 题上比较，同一组配对同时交换 `EQ` 或 `pos=1`。下例用长度 6；`k` 是反事实参考前缀步数，`--after-round` 从 1 计数，`--positions 1` 始终指第一操作位。对每个 `k` 同测第 `k` 与第 `k+1` 次交接，覆盖 Beyond 不同任务的轮次偏移。将 `ckpt` 替换为实际 C 权重；输出文件名含步数，跨种子、任务分别保存在各自目录。

```bash
ckpt="${RUN_ROOT:-runs}/c17/poly-11/checkpoints/step-00005000.pt"
for k in 1 2 3; do
  python PLAN-012/beyond_tasks/run.py probe "$ckpt" --length 6 --split dev --sites eq prefix_pos \
    --positions 1 --prefix-step "$k" --after-round "$k" "$((k+1))" --device cuda \
    > "${ckpt%.pt}-dev-l6-prefix$k.json"
done
```

逐项回报构造配对数、实际交换数、两端原题均答对的配对数（`both_clean_correct.events`），以及这部分配对中接收终点／供体终点／反事实第三终点／其他的次数和概率变化。概率变化只为前三个终点计算。另附 `all_applied` 和中间读出计数。早期两端均答对的样本少时，继续 C 训练并在后续权重复测。用开发集选择观察位点，每任务核对三个种子后单独回报，再商定 D。

Bellman–Ford 可在同一份 C 或 D 权重上额外运行 `eval --paired-swap`，用同一组验证图配对记录末轮前驱由对到错、由错到对的次数：

```bash
python PLAN-012/author_c/run_graph.py eval runs/d17/ford/checkpoints/step-00001000.pt --split val --paired-swap --device cuda
```

三着色的新来源待定。原入口仍通过 `prepare.py coloring` 准备 RUN-CSP 数据，通过 `run_graph.py train --task 3color --steps …` 指定试跑步数。任务切分、参考文献及与作者配置的差异见[任务说明](../tasks.md)。CLRS 数据可在安装 dm-clrs 的环境中用[导出脚本](export_clrs.py)重建。
