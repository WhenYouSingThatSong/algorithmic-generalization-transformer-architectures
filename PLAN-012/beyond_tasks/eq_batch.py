"""Run a single PLAN-012 MR C/D batch. No automatic job discovery or C training."""
import argparse
import csv
from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import torch

from author_c.training import write_json, writer_lock
from . import make_world
from .eq_edit import TASKS, SEEDS, check_world
from .eq_eval import LENGTHS, evaluate, load, paired, table
from .model import ModelConfig

REFERENCE = Path(__file__).resolve().parents[1] / "results-first-batch-20261207"
COMMON = dict(task_source="authors", mode="mr", world_seed=42, width=256, heads=2,
              layers=3, steps=100000, lr=1e-4, batch_size=64, start_length=3,
              max_length=12, curriculum_every=1000, record_every=5000)
EDIT = dict(training="self_correction", site="eq", swap_probability=0.25,
            swap_mode="eq_edit", require_decoded=False, timing="random")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def c_prefix(task, seed):
    doc = (REFERENCE/"RUNS-execution.md").read_text(encoding="utf-8")
    matches = re.findall(rf"^\| {re.escape(task)} \| C \| {seed} \|.*?([a-f0-9]{{16}})…", doc, re.M)
    if len(matches) != 1:
        raise ValueError(f"Missing or ambiguous C record {task}/{seed}")
    return matches[0]


def settings(task, seed, arm, found):
    expected = dict(COMMON, task=task, seed=seed, **(EDIT if arm == "D" else dict(training="normal")))
    diff = {k:(v, found.get(k)) for k,v in expected.items() if found.get(k) != v}
    if diff:
        raise ValueError(f"{task}/{seed}/{arm} settings mismatch: {diff}")


@lru_cache(maxsize=3)
def reference_world(task):
    # Build serially during preflight. The imported KG generator uses global state.
    return make_world(task, COMMON["world_seed"], "authors")


def verify(path, task, seed, arm, device):
    digest = sha(path)
    if arm == "C" and not digest.startswith(c_prefix(task, seed)):
        raise ValueError(f"Historical C digest mismatch: {path}")
    record, world, model = load(path, device)
    settings(task, seed, arm, record["settings"])
    if record["config"] != asdict(ModelConfig()) or record["task"] != task:
        raise ValueError(f"Wrong model or task: {path}")
    summary = record["summary"]
    if (summary["steps"] != COMMON["steps"] or record["history"][-1]["step"] != COMMON["steps"]
            or summary["max_length_seen"] != COMMON["max_length"]):
        raise ValueError(f"Incomplete run: {path}")
    check_world(world)
    fresh = reference_world(task)
    if (fresh.source != world.source or fresh.operator_offset != world.operator_offset
            or not torch.equal(fresh.transitions, world.transitions)
            or not torch.equal(fresh.allowed, world.allowed)):
        raise ValueError(f"Transition data mismatch: {path}")
    dose = summary["interventions"]
    if arm == "D" and not (0 < dose["applied"] <= dose["eligible"] <= dose["examples"]
                           == COMMON["batch_size"] * COMMON["steps"]):
        raise ValueError(f"Invalid dose: {path}")
    return digest, record, world, model


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def historical(task, seed, rows):
    clean = {(x["split"], x["n"]): x for x in rows
             if x["subset"] == "all" and x["mode"] == "native" and x["extra"] == 0}
    for name in ("mr-lengths.csv", "mr-long-dev.csv"):
        for x in read_csv(REFERENCE/name):
            if x["task"] == task and int(x["seed"]) == seed:
                split, n = x.get("split", "dev"), int(x["length"])
                current = clean[split,n]
                yield dict(split=split, n=n, old=int(x["correct"]), new=current["correct"],
                           old_count=int(x["examples"]), new_count=current["count"])


def train(folder, task, seed, device):
    if folder.exists():
        meta = json.loads((folder/"run.json").read_text(encoding="utf-8"))
        settings(task, seed, "D", meta["arguments"])
        if (folder/"model.pt").exists():
            return
        cmd = ["resume", str(folder)]
    else:
        cmd = ["train", "--task", task, "--task-source", "authors", "--seed", str(seed),
               "--mode", "mr", "--output", str(folder), "--training", "self_correction",
               "--swap-mode", "eq_edit", "--site", "eq", "--swap-probability", "0.25"]
    with (folder.parent/f"{folder.name}.log").open("a", encoding="utf-8") as log:
        subprocess.run([sys.executable, "-u", "-m", "beyond_tasks.run", *cmd, "--device", device],
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def one(croot, root, task, seed, device, *, batches=8, batch_size=32):
    d = root/"runs"/task/f"d{seed}"
    d.parent.mkdir(exist_ok=True, parents=True)
    out = root/"reports"/task/str(seed)
    out.mkdir(exist_ok=True, parents=True)
    hashes = {}
    for arm, folder in (("C", croot/f"c{seed}"/task), ("D", d)):
        print(task, seed, arm, folder, device, flush=True)
        if arm == "D":
            train(d, task, seed, device)
        digest, record, world, model = verify(folder/"model.pt", task, seed, arm, device)
        hashes[arm] = digest
        rows = evaluate(model, world, task, out/arm, batches=batches, batch_size=batch_size)
        del model
        write_json(out/arm/"training.json", {k: record[k] for k in ("settings","summary","history")})
        if arm == "C":
            old = list(historical(task, seed, rows))
            table(out/"historical.csv", old)
            print(task, seed, "C replay differences", [x for x in old
                  if x["old"] != x["new"] or x["old_count"] != x["new_count"]], flush=True)
            if torch.device(device).type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()
        del record
    pairs = paired(out/"C/cases.jsonl.gz", out/"D/cases.jsonl.gz", out)
    full = [r for r in pairs if r["subset"] == "all"]
    if len(full) != 2*len(LENGTHS)*9 or any(r["count"] != batches*batch_size for r in full):
        raise ValueError("Incomplete paired evaluation")
    write_json(out/"done.json", dict(task=task, seed=seed, checkpoint_sha256=hashes,
               files={p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob("*"))
                      if p.is_file() and p.name != "done.json"}))


def report(root, task):
    lines = [f"# PLAN-012 · {task} · C/D", "",
             "各列为同一批 test 原题在原轮数下的命中数，格式为 C / D。每行分母见 N。"
             "同源只换 EQ，异源为等幅随机方向。各组的 dev、追加轮数、逐例与下一轮读出见种子目录。", "",
             "|种子|长度|N|干净|同源|异源|", "|---|---|---|---|---|---|"]
    out = root/"reports"/task
    for seed in SEEDS:
        folder = out/str(seed)
        done = json.loads((folder/"done.json").read_text(encoding="utf-8"))
        if (done["seed"] != seed or done["task"] != task
                or any(sha(folder/k) != v for k, v in done["files"].items())):
            raise ValueError(f"Inconsistent reports in {folder}")
        raw = read_csv(folder/"paired.csv")
        items = {(int(x["n"]), x["mode"]):x for x in raw
                 if x["split"] == "test" and x["subset"] == "all" and x["extra"] == "0"}
        for n in LENGTHS:
            vals = [items[n,m] for m in ("native", "edit", "noise")]
            cells = "|".join(f"{v['C']} / {v['D']}" for v in vals)
            lines.append(f"|{seed}|{n}|{vals[0]['count']}|{cells}|")
    lines.extend(["", "## 训练与复核", ""])
    for seed in SEEDS:
        folder = out/str(seed)
        hist = read_csv(folder/"historical.csv")
        diffs = sum(x["old"] != x["new"] or x["old_count"] != x["new_count"] for x in hist)
        s = json.loads((folder/"D/training.json").read_text(encoding="utf-8"))["summary"]
        d = s["interventions"]
        lines.append(f"- {seed} 的 C 回读有 {diffs}/{len(hist)} 格与旧表不同。"
                     f"D 替换 {d['applied']} 题，合格 {d['eligible']} 题，总计 {d['examples']} 题。"
                     f"供体按批内最大注入轮展开 {d['donor_padded_rounds']} 个样本轮。")
    lines.extend(["", "## 追加轮数与下一轮读出", "",
                  "均用 test 全部原题。三联数依次表示原预算、追加 2 轮、追加 4 轮的原题答案命中数。"
                  "最后两列只看同源换态后紧接的一轮，按预设步数对齐。"
                  "命中改题后缀与最终回到原题的交集见 metrics.csv。", "",
                  "|种子|模型|长度|N|干净|同源|异源|下一轮原题|下一轮改题|",
                  "|---|---|---|---|---|---|---|---|---|"])
    for seed in SEEDS:
        for arm in ("C", "D"):
            raw = read_csv(out/str(seed)/arm/"metrics.csv")
            data = {(int(x["n"]), x["mode"], int(x["extra"])): x for x in raw
                    if x["split"] == "test" and x["subset"] == "all"}
            for n in LENGTHS:
                edit = data[n,"edit",0]
                cells = "|".join(" / ".join(data[n,m,t]["correct"] for t in (0,2,4))
                                 for m in ("native","edit","noise"))
                lines.append(f"|{seed}|{arm}|{n}|{edit['count']}|{cells}|"
                             f"{edit['next_native']}|{edit['next_cf']}|")
    lines.extend(["", "## EQ 行为探针", "",
                  "KG 跨题交换取反事实目标不同的子集。Poly 与 FSC 同题换相邻轮，"
                  "不设跨题目标。r 为替换前已完成轮数。均为 test 命中数。", "",
                  "|种子|模型|替换|r|N|干净命中|换后命中原目标|换后命中反事实|输出改变|",
                  "|---|---|---|---|---|---|---|---|---|"])
    for seed in SEEDS:
        for arm in ("C", "D"):
            for x in read_csv(out/str(seed)/arm/"j1-summary.csv"):
                if x["split"] == "test" and (x["mode"] != "cross" or x["subset"] == "distinct"):
                    lines.append(f"|{seed}|{arm}|{x['mode']}|{x['r']}|{x['count']}|"
                                 f"{x['clean_native']}|{x['swap_native']}|"
                                 f"{x['swap_cf'] or '—'}|{x['changed']}|")
    (out/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--devices", type=int, nargs="+", default=[0])
    parser.add_argument("--check", action="store_true", help="Only check saved C and data, using CPU")
    a = parser.parse_args()
    croot, root, task = a.c_root.resolve(), a.out.resolve(), a.task
    if croot == root or croot in root.parents or root in croot.parents:
        parser.error("Use separate roots for historical C and new outputs")
    for seed in SEEDS:
        digest, _, world, _ = verify(croot/f"c{seed}"/task/"model.pt", task, seed, "C", "cpu")
        world.sample(torch.tensor([6,12]), torch.Generator().manual_seed(123))
        print(task, seed, digest, flush=True)
    if a.check:
        return
    if (not 1 <= len(a.devices) <= 3 or len(set(a.devices)) != len(a.devices)
            or any(not 0 <= i < torch.cuda.device_count() for i in a.devices)):
        parser.error("Choose 1–3 distinct, visible CUDA devices")
    root.mkdir(exist_ok=True, parents=True)
    with writer_lock(root):
        pos = TASKS.index(task)
        if pos:
            report(root, TASKS[pos-1])
        def worker(i):
            for seed in SEEDS[i::len(a.devices)]:
                one(croot, root, task, seed, f"cuda:{a.devices[i]}")
        with ThreadPoolExecutor(len(a.devices)) as pool:
            list(pool.map(worker, range(len(a.devices))))
        report(root, task)


if __name__ == "__main__":
    main()
