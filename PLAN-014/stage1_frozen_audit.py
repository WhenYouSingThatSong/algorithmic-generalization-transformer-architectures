"""Read-only audit of the historical wide runs. Never replay optimizer updates."""
import csv
import json
import math
from pathlib import Path

from stage1_codebook_eval import write_csv
from stage1_train import eligible_checkpoint, ranking, teacher_probability

PLAN = Path(__file__).resolve().parent
HISTORY = PLAN / "results-wide-s1"
REPORT = PLAN / "results-frozen-s1"
TF_END = 1563
STEPS = 625


def table(headers, rows):
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(map(str, values)) + " |" for values in lines)


def audit():
    REPORT.mkdir(exist_ok=True)
    with (HISTORY / "val-summary.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 10 or len({(r["cell"], r["seed"]) for r in rows}) != 10:
        raise ValueError("historical validation summary incomplete")
    epochs, comparison, anomalies = [], [], []
    for row in rows:
        cell, seed = row["cell"], row["seed"]
        path = HISTORY / "training" / f"{cell}-s{seed}.jsonl"
        logs = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
        if [e["epoch"] for e in logs] != list(range(1, 11)):
            raise ValueError(path)
        best = max(e["epoch"] for e in logs if e["best_updated"])
        for rec in logs:
            t = rec["epoch"]
            m = rec["val_id"]
            n = m["eligible"]
            if n != 22112 or rec["measured_steps"] != STEPS:
                raise ValueError(path)
            epochs.append(dict(cell=cell, seed=seed, epoch=t, end_step=t*STEPS,
                               future_eligible=eligible_checkpoint(t*STEPS, TF_END),
                               historical_best=t == best, train_loss=rec["train_loss"],
                               preclip_max=rec["max_preclip_norm"], clipped_steps=rec["clipped_steps"],
                               steps=STEPS, distance_errors=n-m["correct"], distance_nodes=n,
                               reach_errors=round((1-m["reach_accuracy"])*n), reach_nodes=n,
                               distance_mae=m["continuous_mae"], pred_legal=m["legal_pred"]))
        current = epochs[-10:]
        if max(logs, key=lambda rec: ranking(rec["val_id"]))["epoch"] != best:
            raise ValueError(f"historical selection differs: {path}")
        e2 = current[1]
        anomalies.append([cell, seed, *(r["distance_errors"] for r in current[:3]),
                          e2["reach_errors"], f'{e2["distance_mae"]:.5f}', f'{e2["train_loss"]:.5f}',
                          f'{e2["preclip_max"]:.3f}', e2["clipped_steps"]])
        comparison.append([cell, seed, best, *[f"{float(row[key])*100:.4f}%" for key in
                            ("TF_exact", "free_exact", "TF_high_base", "TF_pred_legal")],
                           f'{float(row["val_shift_mae"]):.8f}'])
    write_csv(REPORT / "epoch-audit.csv", epochs, [])
    schedule = []
    # LambdaLR applies multiplier(index=step-1) before optimizer update step.
    total = STEPS*10
    warm = math.ceil(.05*total)
    for step in range(STEPS, 3*STEPS+1):
        progress = (step-warm)/(total-warm)
        schedule.append(dict(step=step, epoch=math.ceil(step/STEPS),
                             scheduled_lr=.001*(.01+.99*(1+math.cos(math.pi*progress))/2),
                             tf_probability=teacher_probability(step, TF_END)))
    write_csv(REPORT / "schedule-only.csv", schedule, [])
    old = table(["组", "种子", "历史最佳 E", "TF 精确率", "自由精确率", "高桶 TF", "TF 前驱合法率", "平移 MAE"], comparison)
    early = table(["组", "种子", "E1 距离错", "E2 距离错", "E3 距离错", "E2 可达错", "E2 连续 MAE",
                   "E2 平均训练损失", "E2 裁剪前峰值", "E2 裁剪步数"], anomalies)
    report = f"""# PLAN-014 ｜ 训练日志复核

训练入口在每个 epoch 结束后调用 validation → terminal_counts → model.rollout，无真值替换。每张图只在自身 H 计一次。宽 val_id 有 1,000 张图、22,112 个有效非源终态节点，终态全部可达，故可达性错均为漏达。距离按分类众数或回归取整单独计分。两个错误集合可以重叠。连续 MAE 对分类用概率期望。

{early}

每个 epoch 625 步。上表梯度为整轮裁剪前全局范数最大值，无法定位到某次更新。训练日志只存 epoch 均值、峰值与裁剪计数。[十组共 100 条原始汇总复核](epoch-audit.csv) · [第 625 至 1,875 步的理论日程](schedule-only.csv)

**可观测范围。** E2 为第 626–1,250 步，退火在 E3 的第 1,563 步结束。日程按训练代码重建，未填补逐步实测损失和范数。原训练程序滚动覆盖 last.pt，只另存 best_id.pt 与 warmup.pt。热身快照内可能保存 E1 或 E2 当时最佳权重，需按其 epoch 核实。E2 终态统计无法还原瞬态方向和具体发生轮次，也不足以区分学习率尖峰与反馈级联。相同终态错数无法证明跨 epoch 节点身份相同。

## 历史最佳检查点的验证结果

{old}

分母为 113,300 个真实可达非源节点轮次，高桶 34,206。验证配对采用 0→100。历史最佳与本轮 E10 分列。C0-cls 1234 历史 E1 的 TF / 自由距离错数为 12 / 20，E10 的终态错数为 2，二者分母和轨迹不同，E10 全轨迹须回读权重。

## 冻结评估状态

本地 Git 快照 ec1993f 提供训练日志和断点索引。冻结模型的正式输出由服务器使用原权重生成，入口为 stage1_frozen.py。未收到正式输出前，OOD、错误身份交集、恢复率与隐藏态消融均留空。
"""
    draft = f"""# PLAN-014 阶段 1 ｜ 主文档增量草稿（待研究者审阅）

## 拟补入完成情况与分析

宽底数干净基线 5 个配置 × 2 个种子完成，每组 10 epoch、6,250 次更新。下表使用当时按各自验证集终态距离精确率和距离损失选出的历史最佳权重。TF 与自由运行各计 113,300 个节点轮次。高桶底数 80–115，共 34,206 个节点轮次。验证集配对 0→100 按整数决策计算平移 MAE。

{old}

## 拟补入决策台账

- HOOK-1 暂定同头比较。A、C0、C 采用分类头，回归头保留独立记录，暂停续训。双种子不据个位数差异排序。
- HOOK-6 在宽底数 ID 验证上未触发。C-cls 的高桶 TF 精确率均为 100%，平移 MAE 分别为 0.00000883 和 0.00001765，沿用 2B。此项限定于该验证分布。
- 后续正式选模仅考虑已完成 TF 退火的检查点。本配方要求更新步数 ≥ 1,563，逐 epoch 选模从 E3 起。本轮六组统一冻结 E10 last.pt，历史最佳保留原标识。C0-cls 1234 的 E1 只参与 ID 补查。
- E1–E10 终态曲线来自自由运行。E2 的终态距离与可达性错数见日志复核。逐步实测训练日志缺失，具体成因暂未判定。

## 本轮冻结体检（待实测回填）

按每组、种子和划分回填自然误差、TF 与自由差值、额外轮次曲线、误改率、配对平移、硬换码、隐藏态干预与线性解码、注入恢复与精确算子对照。稳态无真未达节点，幽灵注入单列推进期。结果复核前不启动后续训练。
"""
    if not (REPORT / "oracle-summary.csv").exists():
        from stage1_data import WIDE_CACHE
        from stage1_frozen_inject import export_oracle_sites
        export_oracle_sites(WIDE_CACHE, REPORT)
    with (REPORT / "oracle-summary.csv").open(encoding="utf8") as f:
        oracle = list(csv.DictReader(f))
    oracle_table = table(["划分","方向","图数","中位数","P90","最大值","窗内恢复","超窗"],
                         [[r[k] for k in ("split","direction","graphs","rho_median","rho_p90","rho_max",
                                          "oracle_recovered_by_window","oracle_beyond_window")] for r in oracle])
    report += f"""
## 纯 Bellman 参照（独立于神经网络权重）

每图选择一对同点对称过低和过高估计，幅度从能找到同图供体的 1、2、5 中抽取。稳态所有节点均已达，幽灵只能在推进期注入。ρ 计到整图首次与同一时刻的干净轨迹相等。ID 观察窗为 8–12 轮，深度 20 为 30 轮。精确算子继续计算至命中，模型在观察窗外的情况按右删失处理。

{oracle_table}

[逐图注入点与精确恢复轮数](oracle-sites.csv) · [各方向统计](oracle-summary.csv)

## 可追溯的检查点

日志中只有 A-cls 42 在 E2 更新了前两轮最佳值。第 1,563 步保存的热身文件按原代码内嵌当时最佳权重，远端会按实际 epoch 检查并回读。其余五组不能由 E2 的平均损失复原该轮权重。已登记的 A-cls 1234 历史最佳为 E8，可与 E10 对照。A-cls 42 的历史最佳即 E10，C0-cls 1234 为 E1。未单独保存的轮次保留计数，不推定错点身份。
"""
    (REPORT / "训练日志复核.md").write_text(report, encoding="utf-8")
    (REPORT / "主文档增量待审.md").write_text(draft, encoding="utf-8")
    print(early)


if __name__ == "__main__":
    audit()
