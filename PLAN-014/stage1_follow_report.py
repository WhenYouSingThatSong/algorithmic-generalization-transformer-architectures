"""Standalone Markdown handoff, plus machine-readable evidence for reproducibility."""
from collections import Counter, defaultdict
import csv
import shutil

from stage1_frozen_audit import HISTORY, table
from stage1_followup import (CASES, CONTROLS, HIST, audit_steps, check_case,
                             digest, jsonl, read, write, write_csv)


def trajectories(case):
    """Common ±5 historical cohort. Use observed predictions, including unreachable outputs."""
    id_keys = ("split", "mode", "graph_seed", "node", "delta")
    selected = {}
    for r in read(case / "injection-cases.csv"):
        if r["delta"] == "-5" and r["initial_node_ok"] == r["fields_changed"] == "1":
            selected[tuple(r[k] for k in id_keys)] = r
    counts = defaultdict(Counter)
    paths = defaultdict(list)
    with (case / "injection-rounds.csv").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            key = tuple(r[k] for k in id_keys)
            if key not in selected:
                continue
            t = int(r["R"])
            error = int(r["injected_branch_distance"]) - int(r["true_distance"])
            state = str(error) if int(r["injected_branch_reached"]) else "U"
            if len(paths[key]) != t-1:
                raise ValueError("missing or duplicated round")
            paths[key].append(state)
            c = counts[key[:2], t]
            c.update(n=1, hits=int(r["node_ok"]), clean=int(r["clean_node_ok"]),
                     downstream=int(r["downstream_new"]), unreached=int(state == "U"),
                     unchanged=int(state == "-5"), partial=int(state != "U" and -5 < error < 0),
                     below=int(state != "U" and error < -5), above=int(state != "U" and error > 0))
    top = defaultdict(Counter)
    for key, r in selected.items():
        path = paths[key]
        if len(path) != int(r["window"]):
            raise ValueError("incomplete trajectory")
        top[key[:2]][" → ".join(["-5", *path[:5]])] += 1
    rows = []
    for ((split, mode), t), c in sorted(counts.items()):
        if c["n"] != sum(c[k] for k in ("hits", "unreached", "unchanged", "partial", "below", "above")):
            raise ValueError("trajectory bins do not close")
        rows.append(dict(split=split, mode=mode, R=t, **c))
    return rows, [[*key, path, n, sum(hist.values())] for key, hist in sorted(top.items())
                  for path, n in hist.most_common(3)]


def publish(root, baseline):
    dest = root / ("frozen-report" if baseline else "tf-report")
    dest.mkdir(exist_ok=True)
    cases = CASES if baseline else CONTROLS
    md = ["# PLAN-014 阶段 1 · " + ("冻结补测" if baseline else "显式字段 TF-only 对照"),
          "统一使用 E10 last.pt。距离命中按真实可达非源节点的分类众数计算。TF 只喂入上轮真值距离和可达位，"
          "C 的隐藏态随分支滚动。FR 为自由运行。主表计每图第 1 至 H 轮，长展开独立记账。"
          "test_id、val_id、width 和 sparse 的底数为 0–115，depth12/16/20 为 0，shift 为 100。"
          "延迟和换态探针另将 test_id 平移至 0。"
          "同图轨迹和多轮节点存在相关性，表内计数不能直接视为独立样本。"]
    if not baseline:
        md.append("四组均从头训练 10 个 epoch，每组 6,250 次更新，所有交接的显式字段均喂真值。"
                  "原对照为前 1,563 步线性退火、之后完全自由运行。按种子分列，比较同时涉及输入软度、"
                  "轨迹分布和优化过程。旧实验缺逐步日志，不能用新日志重建历史 E2 或单独认定抖动成因。")
    tables = defaultdict(list)
    primary, main, details, ablation, learning, hashes, paired = [], [], [], [], [], [], []
    for cell, seed in cases:
        label = f"{cell}-s{seed}"
        case = root / ("frozen" if baseline else "tf-eval") / label
        meta = check_case(case, cell, seed, baseline)
        sha = meta["checkpoint"]["sha256"]
        hashes.append([label, sha])
        tag = dict(cell=cell, seed=seed)
        if not baseline:
            run = root / "tf-runs" / cell / f"seed-{seed}"
            if digest(run / "last.pt") != sha:
                raise ValueError("changed TF-only checkpoint")
            epochs = audit_steps(run)
            old_epochs = list(jsonl(HISTORY / "training" / f"{label}.jsonl"))
            for old, now in zip(old_epochs, epochs, strict=True):
                n = now["val_id"]["eligible"]
                learning.append([label, now["epoch"], n, n-old["val_id"]["correct"],
                                 n-now["val_id"]["correct"], n-now["val_id_tf"]["correct"],
                                 f'{now["train_loss"]:.6g}', f'{now["max_preclip_norm"]:.6g}', now["clipped_steps"]])
            for name in ("steps", "training"):
                shutil.copyfile(run / f"{name}.jsonl", dest / f"{label}-{name}.jsonl")
            prior = root / "frozen" / label
            def paired_points(folder):
                return {(r["split"], r["mode"], r["delta"], r["graph_seed"], r["node"]): r
                        for r in read(folder / "injection-cases.csv")
                        if r["initial_node_ok"] == r["fields_changed"] == "1"
                        and (cell != "C-cls" or r["all_donors"] == "1")}
            old_points, new_points = paired_points(prior), paired_points(case)
            common = defaultdict(Counter)
            for key in sorted(old_points.keys() & new_points.keys()):
                a, b = old_points[key], new_points[key]
                common[key[:3]].update(n=1, old=int(a["next_node"]), new=int(b["next_node"]),
                                       gained=int(a["next_node"] < b["next_node"]),
                                       lost=int(a["next_node"] > b["next_node"]),
                                       spread_old=int(a["downstream_distinct"]),
                                       spread_new=int(b["downstream_distinct"]))
            for (split, mode, delta), c in sorted(common.items()):
                paired.append([label, split, mode, delta, c["n"], c["old"], c["new"],
                               c["gained"], c["lost"], c["spread_old"], c["spread_new"]])
        history = {r["split"]: r for r in read(HIST / "rollout.csv") if r["cell"] == cell
                   and int(r["seed"]) == seed and r["bucket"] == "all" and r["axis"] == "overall"}
        for r in read(case / "follow-rollout.csv"):
            if r["bucket"] != "all" or r["axis"] != "overall":
                continue
            n = int(r["distance_nodes"])
            old = history[r["split"]]
            main.append([label, r["split"], n, *([] if baseline else
                         [n-int(old["tf_hits"]), n-int(old["fr_hits"])]),
                         n-int(r["tf_hits"]), n-int(r["fr_hits"]), n-int(r["fr_pred_hits"]),
                         r["fr_false_reach"], r["true_unreached"], r["fr_false_unreach"]])
        for filename in ("follow-rollout", "recovery-summary", "injection-summary", "hidden-delay",
                         "hidden-swap", "hidden-single-swap", "hidden-dynamics", "test-shift",
                         "hidden-ablation", "hidden-decoding"):
            p = case / f"{filename}.csv"
            if p.exists():
                tables[filename].extend({**tag, **r} for r in read(p))
        if cell == "C-cls":
            for cohort, records in [("原训练", read(HIST / "hidden-ablation.csv"))] + (
                    [] if baseline else [("TF-only", read(case / "hidden-ablation.csv"))]):
                for r in records:
                    if r.get("seed", str(seed)) == str(seed) and r["scope"] == "all" and r["mode"] == "zero":
                        ablation.append([label, cohort, r["split"], r["node_rounds"], r["clean_distance_hits"],
                                         r["distance_hits"], r["clean_predecessor_hits"], r["predecessor_hits"]])
        trace, top = trajectories(case)
        tables["low5-trajectory"].extend({**tag, **r} for r in trace)
        primary.extend([[label, r["split"], r["mode"], r["R"], r["n"], r["hits"], r["clean"],
                         r["unchanged"], r["partial"], r["below"], r["above"], r["unreached"],
                         r["downstream"]] for r in trace if r["R"] <= 5])
        details.extend([f"## {label}", (case / "injection.md").read_text(encoding="utf8"),
                        "低估 5 后各分支最常见的三条误差轨迹。第一项为注入值，随后是第 1 至 5 轮的预测减真值，U 表示预测未达。",
                        table(["划分", "干预", "路径", "次数", "分母"], top),
                        (case / "recovery.md").read_text(encoding="utf8"),
                        (case / "hidden.md").read_text(encoding="utf8")])
    md.extend(["## 八划分逐轮累计错误",
               table(["组", "划分", "可达分母", *([] if baseline else ["原 TF 错", "原 FR 错"]),
                      "TF 错", "FR 错", "FR 前驱错", "FR 幽灵", "未达分母", "FR 漏达"], main),
               "## C 的 h 置零对照",
               table(["组", "训练", "划分", "分母", "原距离命中", "置零命中", "原前驱合法", "置零合法"], ablation)])
    if learning:
        md.extend(["## 每个 epoch 的 val_id 终态与训练稳定性",
                   table(["组", "E", "分母", "原 FR 错", "新 FR 错", "新 TF 错", "新损失",
                           "新裁剪前峰值", "新裁剪步数 / 625"], learning),
                   "## 原训练与 TF-only 的同点对照",
                   "限两组注入前都正确且字段实际改变的同图同点。C 另限六档均有供体。"
                   "新对、转错对比两种训练的次轮命中，扩散列是各图窗口内不同下游新增错点数之和。"
                   "没有共同合格点的组合不列，单组原始分母见后文。",
                   table(["组", "划分", "干预", "Δ", "共同分母", "原次轮对", "新次轮对", "新对",
                          "转错", "原扩散", "新扩散"], paired)])
    md.extend(["## 低估 5 后前五轮",
               "仅要求注入前目标点联合正确且显式字段有变化。每轮分别计数，允许复发。下游列为合计新增错误节点数，"
               "按相同轮次未干预分支正确且干预后错误、从注入点有向可达计数，剔除源点和目标点。"
               "点对、图对以及同点六个幅度的对照分组见下方明细。"
               "换态敏感性与质心距离只描述表示变化，无法单独识别隐式时钟。",
               table(["组", "划分", "干预", "R", "点数", "已对", "干净对", "仍−5", "−4至−1", "<−5",
                      ">0", "漏达", "下游"], primary),
               *details, "## E10 检查点", table(["组", "SHA-256"], hashes)])
    for name, rows in tables.items():
        write_csv(dest / f"{name}.csv", rows, [])
    report = dest / ("冻结补测.md" if baseline else "TF-only对照.md")
    report.write_text("\n\n".join(md)+"\n", encoding="utf8")
    write(dest / "manifest.json", dict(checkpoints=dict(hashes),
          files={p.name: digest(p) for p in dest.iterdir() if p.is_file() and p.name != "manifest.json"}))
    print(report, flush=True)
