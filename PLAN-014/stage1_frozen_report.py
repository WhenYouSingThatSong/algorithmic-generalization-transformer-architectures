"""Assemble the six completed E10 evaluations, ID-only controls and review draft."""
import argparse
from collections import defaultdict
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from stage1_codebook_eval import write_csv
from stage1_frozen import CASES, REFERENCE, SPLITS, PROBES
from stage1_frozen_audit import REPORT, PLAN, table

BASE = {"val_id":"0–115", "test_id":"0–115", "width":"0–115", "sparse":"0–115",
        "depth12":"0", "depth16":"0", "depth20":"0", "shift":"100（与 test_id 配对）"}


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def report(root, dst):
    ref = json.loads(REFERENCE.read_text(encoding="utf8"))["splits"]
    totals = defaultdict(list)
    seen = {}
    main = []
    for cell, seed in CASES:
        case = root / f"{cell}-s{seed}"
        record = json.loads((case / "done.json").read_text(encoding="utf8"))
        ck = record["checkpoint"]
        if (ck["cell"], ck["seed"], ck["epoch"], ck["file"]) != (cell, seed, 10, "last.pt"):
            raise ValueError(f"{case}: mixed checkpoint identity")
        tag = dict(cell=cell, seed=seed)
        totals["checkpoints"].append(dict(**tag, epoch=10, sha256=ck["sha256"], device=record["device"]))
        for split in SPLITS:
            path = case / split
            info = dict(**tag, split=split, base_rule=BASE[split])
            overall, terminal = (record["summaries"][split][key] for key in ("overall", "terminal"))
            if overall["distance_nodes"] != ref[split]["denominators"]["node_rounds"]:
                raise ValueError(f"{path}: wrong denominator")
            rows = read(path / "rollout.csv")
            if split == "val_id" and ck.get("historical_val"):
                old = ck["historical_val"]
                totals["terminal-recheck"].append(dict(**tag, recorded_n=old["eligible"],
                    replay_n=terminal["distance_nodes"], recorded_hits=old["correct"],
                    replay_hits=terminal["fr_hits"], delta_hits=terminal["fr_hits"]-old["correct"]))
            if split in PROBES:
                if {int(r["index"]) for r in rows if r["axis"] == "extra"} != set(range(1,51)):
                    raise ValueError(f"{path}: incomplete long rollout")
                cases = read(path / "injection-cases.csv")
                if len(cases) != ref[split]["graphs"]*(6 if cell=="C-cls" else 3):
                    raise ValueError(f"{path}: missing injection cases")
                for name in ("injection-summary", "clean-control", "injection-by-budget"):
                    totals[name].extend({**info, **r} for r in read(path / (name+".csv")))
            if cell != "A-cls" and split in (*PROBES,"val_id"):
                for name in ("read-probe","entropy"):
                    totals[name].extend({**info, **r} for r in read(path / (name+".csv")))
            totals["rollout"].extend({**info, **r} for r in rows)
            totals["recovery"].extend({**info, **r} for r in read(path / "recovery.csv"))
            main.append([cell, seed, split, BASE[split], overall["distance_nodes"],
                         overall["distance_nodes"]-overall["tf_hits"], overall["distance_nodes"]-overall["fr_hits"],
                         f'{overall["tf_minus_fr"]:.7f}', terminal["distance_nodes"]-terminal["fr_hits"],
                         terminal["distance_nodes"], overall["fr_false_reach"], overall["true_unreached"],
                         overall["fr_false_unreach"]])
        if cell == "C-cls":
            for name in ("hidden-ablation","hidden-decoding"):
                totals[name].extend({**tag, **r} for r in read(case / (name+".csv")))
        totals["test-shift"].extend({**tag, **r} for r in read(case / "test-shift.csv"))
        warm = json.loads((case / "warmup-audit.json").read_text(encoding="utf8"))
        totals["warmup"].append({**tag, **{k:v for k,v in warm.items() if k!="at_1563"}})
        controls = {10:"val_id", "step1563":"step1563-val"}
        if warm["embedded_epoch"] == 2:
            controls[2] = "E2-val"
        if cell in ("A-cls","C0-cls") and seed == 1234:
            e = 8 if cell == "A-cls" else 1
            controls[e] = f"E{e}-val"
        for epoch, folder in controls.items():
            path = case / folder
            values = read(path / "rollout.csv")
            g1, = [r for r in values if r["axis"]=="overall" and r["bucket"]=="all"]
            if int(g1["distance_nodes"]) != ref["val_id"]["denominators"]["node_rounds"]:
                raise ValueError(path)
            totals["val-comparison"].append(dict(**tag, snapshot=epoch, **g1))
            if epoch in (10,8,1):
                errors = read(path / "terminal_errors.csv")
                label = f"{cell}-s{seed}-E{epoch}"
                seen[label] = {(r["graph_seed"], r["node"]) for r in errors
                               if r["true_reach"] == "1" and r["true_distance"] != r["predicted_distance"]}
                totals["val-terminal-errors"].extend(dict(**tag, epoch=epoch, **r) for r in errors)
    for a,b in combinations(seen,2):
        overlap = sorted(seen[a] & seen[b])
        totals["val-overlap"].append(dict(a=a,b=b,n_a=len(seen[a]),n_b=len(seen[b]),
                                          shared=len(overlap),shared_graph_node_json=json.dumps(overlap)))
    for seed in (42,1234):
        case = root / f"C-reg-s{seed}"
        if (case/"done.json").exists():
            totals["rounding"].extend(dict(seed=seed,**r) for r in read(case/"rounding.csv"))
    dst.mkdir(parents=True,exist_ok=True)
    for name, values in totals.items():
        write_csv(dst / (name+".csv"), values, ["cell","seed","epoch","graph_seed","node"])
    note = table(["配置","种子","划分","底数","可达分母","TF 错","自由错","TF−自由准确率",
                  "终态错","终态分母","幽灵","未达分母","漏达"],main)
    text = """# PLAN-014 ｜ E10 冻结评估

六组均取第 10 个 epoch 的 last.pt。距离按分类众数，按各图 1 至 H 轮真实可达非源节点计数。终态按各自 H 计票。幽灵与漏达分别以未达和可达节点轮次为分母。逐轮、长展开和节点分桶见 rollout.csv，首次错误恢复见 recovery.csv。空分母留空。

""" + note
    def detail(name, title, keys, condition=lambda r: True):
        rows = [[r[k] for k in keys] for r in totals[name] if condition(r)]
        return "\n\n## " + title + "\n\n" + table(keys, rows)
    text += detail("val-comparison", "验证集历史检查点与 E10",
                   ["cell","seed","snapshot","distance_nodes","fr_hits","tf_hits","fr_pred_hits","tf_pred_hits"])
    text += detail("rollout","长展开",["cell","seed","split","index","distance_nodes","fr_hits","fr_pred_hits"],
                   lambda r:r["axis"]=="extra" and r["index"] in ("5","10","20","50"))
    text += detail("test-shift","配对平移（残差按 100−b 计算）",
                   ["cell","seed","mode","node_rounds","mean_abs_decision_residual"],lambda r:r["direction"]=="all")
    text += detail("hidden-ablation","隐藏态干预",["seed","split","mode","node_rounds","distance_hits","predecessor_hits"],
                   lambda r:r["scope"]=="all")
    text += detail("hidden-decoding","线性解码",["seed","split","node_rounds","mae","r2","rounded_accuracy"],
                   lambda r:r["scope"]=="all")
    text += detail("read-probe","硬换码（从第 2 轮起）",
                   ["cell","seed","split","mode","node_rounds","native_distance_hits","hard_distance_hits"],
                   lambda r:r["axis"]=="read_boundary")
    text += detail("injection-summary","单点注入（整图恢复按首次命中，额外轮数仅统计窗口内恢复者）",
                   ["cell","seed","split","direction","mode","eligible_nodes","next_node_sum","eligible_graphs",
                    "recovered_graphs","censored_graphs","median_extra_recovered","clean_next_self_mean",
                    "injected_next_self_mean"])
    (dst/"冻结评估.md").write_text(text+"\n",encoding="utf8")
    template = REPORT / "主文档增量待审.md"
    if template.is_file():
        draft=template.read_text(encoding="utf8").split("## 本轮冻结体检")[0]
        (dst/"主文档增量待审.md").write_text(draft+"## 冻结评估附表（待审）\n\n"+text,encoding="utf8")
    files = {}
    with ZipFile(dst / "frozen-raw.zip", "w", compression=ZIP_DEFLATED) as archive:
        for cell, seed in CASES + [("C-reg", s) for s in (42, 1234)]:
            folder = root / f"{cell}-s{seed}"
            if not (folder / "done.json").is_file():
                continue
            for p in sorted(folder.rglob("*")):
                if p.is_file() and p.suffix in (".csv", ".json"):
                    key = p.relative_to(root).as_posix()
                    files[key] = hashlib.sha256(p.read_bytes()).hexdigest()
                    archive.write(p, key)
    (dst/"raw-sha256.json").write_text(json.dumps(files,indent=2),encoding="utf8")
    print(f"{len(main)} split rows, {len(files)} source files. {dst}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PLAN.parent/"tmp/plan014-frozen")
    parser.add_argument("--out", type=Path, default=REPORT/"evaluation")
    args = parser.parse_args()
    report(args.root, args.out)
