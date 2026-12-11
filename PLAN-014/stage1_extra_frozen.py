"""Read-only E10 collection for the five additional PLAN-014 seeds."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import gzip
from pathlib import Path
import shutil
import tempfile

import torch

from stage1_eval import array
from stage1_extra_dispatch import CLEAN, SEEDS, TF
from stage1_follow_rollout import EXTENDED, run_rollout_follow
from stage1_followup import (OLD_RUNS, PLAN, REFERENCE, WIDE_CACHE, artifacts, audit_steps,
                             check_probes, digest, evaluate_case, load_data, load_model,
                             read, read_json, verify_rollout, write)
from stage1_frozen import SPLITS

TF_RUNS = PLAN.parent / "tmp/plan014-extra-tf"
DEST = PLAN / "results-extra-frozen-s1"
PROTOCOL = "plan014-extra-e10-raw-v1"
VAL_FILES = ("metrics.json", "g1.csv", "error-histogram.csv", "paired-b.csv", "read-probe.csv", "entropy.csv")


def vector(values):
    return " ".join(map(str, values.tolist()))


def write_graphs(path, dataset):
    """Ground truth and incoming slots shared by every run on this split."""
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["graph_seed", "base", "source", "H", "node", "incoming", "weights",
                         "distance_0_H", "parent_bits_0_H"])
        for ex in dataset:
            for node, neighbors in enumerate(ex.neighbors):
                writer.writerow([ex.seed, ex.base, ex.source, ex.depth, node, vector(neighbors),
                                 vector(ex.weights[node]), vector(ex.distance[:, node]),
                                 vector(ex.parent_bits[:, node])])


class Decisions:
    """Stream both branches, including correct and unreachable nodes, without batch padding."""

    def __init__(self, stage, stack, splits, regression):
        self.writers = {}
        self.counts = Counter()
        self.regression = regression
        fields = ["d", "reach", "parent_slot"]
        if regression:
            fields.append("scalar")
        for split in splits:
            stream = stack.enter_context(gzip.open(stage / f"{split}.csv.gz", "wt",
                                                   encoding="utf8", newline="", compresslevel=3))
            writer = csv.writer(stream)
            writer.writerow(["graph_seed", "round", *[f"{mode}_{f}" for mode in ("fr", "tf") for f in fields]])
            self.writers[split] = writer

    def __call__(self, split, examples, t, extra, free, forced, free_out, forced_out):
        columns = []
        for obs, output in ((free, free_out), (forced, forced_out)):
            columns.extend((obs["guessed"].astype("int64"), obs["reached"].astype("int8"),
                            array(output.pred_logits.argmax(dim=-1))))
            if self.regression:
                columns.append(array(output.distance))
        for i, ex in enumerate(examples):
            if t <= ex.depth + extra:
                n = len(ex.neighbors)
                self.writers[split].writerow([ex.seed, t, *(vector(col[i, :n]) for col in columns)])
                self.counts[split] += 1


def check_counts(counts, datasets):
    for split, dataset in datasets.items():
        extra = 50 if split in EXTENDED else 0
        expected = sum(ex.depth + extra for ex in dataset)
        if counts.get(split) != expected:
            raise ValueError(f"{split}: expected {expected} graph-rounds, got {counts.get(split)}")


def check_logs(run, tf_only, reference, seed, config):
    epochs = audit_steps(run, tf_only=tf_only)
    report = read_json(run / "val-diagnostics/metrics.json")
    checkpoint = report["checkpoint"]
    selected = "last.pt" if tf_only else "best_id.pt"
    epoch = 10 if tf_only else max(e["epoch"] for e in epochs if e["best_updated"])
    if (report["split"] != "val_id" or report["graphs"] != reference["val_id"]["graphs"]
            or report["payload_sha256"] != reference["val_id"]["payload_sha256"]
            or checkpoint["file"] != selected or checkpoint["sha256"] != digest(run / selected)
            or checkpoint["epoch"] != epoch or checkpoint["seed"] != seed or checkpoint["config"] != config):
        raise ValueError(f"{run}: inconsistent validation provenance")
    return epochs[-1], checkpoint


def check_outputs(case, cell, seed, final):
    rows = read(case / "follow-rollout.csv")
    end, = (r for r in rows if r["axis"] == "terminal" and r["split"] == "val_id" and r["bucket"] == "all")
    for mode, key in (("fr", "val_id"), ("tf", "val_id_tf")):
        if key in final and (int(end["distance_nodes"]), int(end[mode + "_hits"])) != (
                final[key]["eligible"], final[key]["correct"]):
            raise ValueError(f"{case}: {mode} E10 validation replay mismatch")
    if cell.endswith("-cls"):
        verify_rollout(rows, cell, seed, False)
        check_probes(case, cell, seed, False)


@torch.inference_mode()
def collect(dest, kind, cell, seed, data, reference, device):
    tf_only = kind == "tf"
    run = (TF_RUNS if tf_only else OLD_RUNS) / cell / f"seed-{seed}"
    path = run / "last.pt"
    case = dest / f"{kind}-{cell}-s{seed}"
    regression = cell.endswith("-reg")
    datasets = {"val_id": data["val_id"]} if regression else data
    model, checkpoint = load_model(path, cell, seed, reference, device, epoch=10, tf_only=tf_only)
    final, selected = check_logs(run, tf_only, reference, seed, checkpoint["config"])
    sources = [run / "steps.jsonl", run / "training.jsonl"]
    sources.extend(run / "val-diagnostics" / name for name in VAL_FILES)
    for source in sources:
        if not source.stat().st_size:
            raise ValueError(f"{source}: empty input")
    provenance = dict(protocol=PROTOCOL, kind=kind, checkpoint=checkpoint, original_val=selected,
                      cache_audit=digest(REFERENCE),
                      logs={p.relative_to(run).as_posix(): digest(p) for p in sources})
    if case.exists():
        meta = read_json(case / "done.json")
        if any(meta[k] != v for k, v in provenance.items()) or meta["files"] != artifacts(case):
            raise ValueError(f"{case}: changed inputs or outputs")
        check_counts(meta["graph_rounds"], datasets)
        check_outputs(case, cell, seed, final)
        print(f"Verified {case.name}", flush=True)
        return

    print(f"Collecting {case.name}", flush=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp) / case.name
        (stage / "val-diagnostics").mkdir(parents=True)
        for source in sources:
            shutil.copyfile(source, stage / source.relative_to(run))
        with ExitStack() as stack:
            record = Decisions(stage, stack, datasets, regression)
            if regression:
                run_rollout_follow(model, datasets, device, 32, stage, record=record)
            else:
                evaluate_case(model, datasets, device, stage, cell, seed, False, record=record)
        check_counts(record.counts, datasets)
        check_outputs(stage, cell, seed, final)
        # Only data files go into the handoff. The legacy routines also
        # render local narrative fragments inside the temporary directory.
        for name in ("recovery.md", "injection.md", "hidden.md"):
            (stage / name).unlink(missing_ok=True)
        write(stage / "done.json", dict(**provenance, graph_rounds=record.counts, files=artifacts(stage),
                                        torch_version=str(torch.__version__), device=device))
        stage.rename(case)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    reference = read_json(REFERENCE)["splits"]
    data = load_data(WIDE_CACHE, reference)
    DEST.mkdir(parents=True, exist_ok=True)
    graphs = DEST / "graphs"
    graphs.mkdir(exist_ok=True)
    for split in SPLITS:
        path = graphs / f"{split}.csv"
        scratch = path.with_suffix(".tmp")
        write_graphs(scratch, data[split])
        scratch.replace(path)
    cases = {}
    for seed in SEEDS:
        for kind, cells in (("clean", CLEAN), ("tf", TF)):
            for cell in cells:
                collect(DEST, kind, cell, seed, data, reference, args.device)
                name = f"{kind}-{cell}-s{seed}"
                cases[name] = digest(DEST / name / "done.json")
    write(DEST / "manifest.json", dict(protocol=PROTOCOL, cases=cases, graphs=artifacts(graphs),
                                       cache_audit=digest(REFERENCE), script=digest(Path(__file__))))
    print(f"Collected {len(cases)} E10 cases", flush=True)


if __name__ == "__main__":
    main()
