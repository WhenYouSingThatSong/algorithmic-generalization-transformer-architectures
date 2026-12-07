"""Export the existing PLAN-012 clean MR evaluations; no model or GPU is needed."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path


TASKS = ("poly-11", "fsc-s16-f8-a100", "kg-r8-d8")
SEEDS = (17, 18, 19)
LENGTHS = (6, 12, 16, 24)
ENDPOINTS = ("recipient", "donor", "counterfactual", "other")


def probe_rows(report, task, seed, step, k):
    if (report["task"], report["training"], report["probe"], report["split"], report["length"],
        report["budget"], report["prefix_step"], report["require_decoded"]) != (
            task, "normal", "three-endpoint", "dev", 6, 6, k, False):
        raise ValueError("Unexpected task, probe, length, step, or readout filter")
    expected = {(r, site, pos) for r in (k, k + 1) for site, pos in (("eq", 6), ("prefix_pos", 1))}
    rows = []
    for result in report["results"]:
        r, site, pos = result["after_round"], result["site"], result["position"]
        key = (r, site, pos)
        if key not in expected:
            raise ValueError(f"Unexpected or duplicate probe condition {key}")
        expected.remove(key)
        row = dict(task=task, seed=seed, checkpoint_step=step, prefix_step=k, after_round=r,
                   site=site, position=pos, pairs_constructed=report["constructed_pairs"]["used"])
        read = result["intermediate_readout"]
        row.update(readout_correct=read.get("correct", 0), readout_examples=read.get("examples", 0))
        for source, prefix in (("all_applied", "all"), ("both_clean_correct", "both")):
            group = result[source]
            if sum(group[name] for name in ENDPOINTS) != group["events"]:
                raise ValueError(f"Endpoint counts disagree for {source}, {key}")
            row[f"{prefix}_events"] = group["events"]
            for name in ENDPOINTS:
                row[f"{prefix}_{name}"] = group[name]
                if name != "other":
                    row[f"{prefix}_delta_p_{name}"] = group["mean_probability_change"][name]
        if not 0 <= row["both_events"] <= row["all_events"] <= row["pairs_constructed"]:
            raise ValueError(f"Invalid pair denominators for {key}")
        rows.append(row)
    if expected:
        raise ValueError(f"Missing conditions: {sorted(expected)}")
    return rows


def length_rows(report, task, seed, split):
    if (report["task"], report["training"], report["model"], report["split"], report["probe"]) != (
            task, "normal", "mr", split, "clean"):
        raise ValueError("Unexpected clean evaluation settings")
    rows = []
    for row in report["results"]:
        if row["length"] in LENGTHS and row["rounds"] == row["length"]:
            rows.append(dict(task=task, seed=seed, split=split, length=row["length"], rounds=row["rounds"],
                             correct=row["correct"], examples=row["examples"], accuracy=row["accuracy"]))
    if sorted(row["length"] for row in rows) != list(LENGTHS):
        raise ValueError(f"Missing or duplicate matched-round evaluation: expected lengths {LENGTHS}")
    return rows


def write_table(path, rows):
    partial = path.with_suffix(".csv.partial")
    with partial.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(path)


def load_rows(path, extract, *args):
    try:
        return extract(json.loads(path.read_text(encoding="utf-8")), *args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def export_probes(root, out):
    probes, audit = [], []
    for task in TASKS:
        for seed in SEEDS:
            folder = root / f"c{seed}" / task
            for step in range(5000, 100001, 5000):
                counts = Counter()
                for k in (1, 2, 3):
                    path = folder / "checkpoints" / f"step-{step:08d}-dev-l6-prefix{k}.json"
                    rows = load_rows(path, probe_rows, task, seed, step, k)
                    probes.extend(rows)
                    counts.update(files=1, conditions=len(rows),
                                  both_nonempty=sum(x["both_events"] > 0 for x in rows),
                                  both_at_least_250=sum(x["both_events"] >= 250 for x in rows))
                audit.append(dict(task=task, seed=seed, checkpoint_step=step, **counts))
    final = [row for row in probes if row["checkpoint_step"] == 100000]
    for name, rows in (("mr-final", final), ("mr-all", probes), ("mr-coverage", audit)):
        write_table(out / f"{name}.csv", rows)
    print(f"{sum(row['files'] for row in audit)} probe files; {len(probes)} raw conditions; "
          f"{len(final)} final conditions")


def export_lengths(root, out):
    lengths = []
    for task in TASKS:
        for seed in SEEDS:
            folder = root / f"c{seed}" / task
            for split, filename in (("dev", "dev-trajectory.json"), ("test", "test.json")):
                lengths.extend(load_rows(folder / filename, length_rows, task, seed, split))
    write_table(out / "mr-lengths.csv", lengths)
    print(f"{len(lengths)} clean length rows")


def export(root, out, only=None):
    out.mkdir(parents=True, exist_ok=True)
    if only != "lengths":
        export_probes(root, out)
    if only != "probes":
        export_lengths(root, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--only", choices=("probes", "lengths"), help="Export either input set independently")
    args = parser.parse_args()
    export(args.runs, args.output, args.only)
