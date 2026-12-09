"""Historical G0 validation errors and within-graph base translation on fixed val_id graphs."""

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from stage1_data import DEFAULT_CACHE
from stage1_eval import array, with_fields
from stage1_g1 import BASE_BINS, FROZEN_G0_SOURCE, PLAN, PROBE_DIR, g0_validation, load_g0
from stage1_smoke import write


MODES = ("teacher_forced", "free_run")
ANCHORS = (0, 30, 60)


def at_base(batch, base):
    anchors = torch.full_like(batch.inputs.base, base)
    offset = (anchors - batch.inputs.base)[None, :, None]
    return replace(batch, inputs=replace(batch.inputs, base=anchors),
                   distance=torch.where(batch.reached, batch.distance + offset, batch.distance))


@torch.no_grad()
def readout(model, batch):
    x = batch.inputs
    free = forced = model.initial_state(x)
    parts = []
    previous = batch.target(0)
    for t in range(1, int(batch.depth.max()) + 1):
        forced_out = model.step(x, with_fields(forced, previous))
        free_out = model.step(x, free)
        forced, free = forced_out.state, free_out.state
        d, r, parents = batch.target(t)
        mask = (t <= batch.depth)[:, None] & x.valid & ~x.source & r
        fields = [x.base[:, None].expand_as(d), d]
        for out in (forced_out, free_out):
            guessed = out.pred_logits.argmax(-1, keepdim=True)
            fields.extend((out.distance, parents.gather(-1, guessed).squeeze(-1)))
        parts.append(array(torch.stack([v[mask] for v in fields], dim=-1)))
        previous = d, r, parents
    return np.concatenate(parts)


def describe(x):
    return dict(mean=float(x.mean()), std=float(x.std()), min=float(x.min()),
                p10=float(np.quantile(x, .10)), median=float(np.median(x)),
                p90=float(np.quantile(x, .90)), max=float(x.max()))


def hit_fractions(histogram):
    counts = {int(error): count for error, count in histogram.items()}
    n = sum(counts.values())
    bands = {"exact_fraction": 0, "within_1_fraction": 1, "within_2_fraction": 2, "within_5_fraction": 5}
    return {name: sum(v for e,v in counts.items() if abs(e) <= limit)/n if n else None
            for name, limit in bands.items()}


def errors(rows):
    reports = []
    bins = [("all", np.ones(len(rows), dtype=bool))]
    bins.extend((f"{lo}-{hi}", (lo <= rows[:, 0]) & (rows[:, 0] <= hi)) for lo, hi in BASE_BINS)
    for i, mode in enumerate(MODES):
        for label, mask in bins:
            block = rows[mask]
            counts = dict(mode=mode, base=label, node_rounds=len(block))
            if len(block):
                truth, pred = block[:, 1].astype(float), block[:, 2+2*i].astype(float)
                residual = pred - truth
                signed = (pred.round() - truth).astype(int)
                keys, freq = np.unique(signed, return_counts=True)
                counts.update(distance_hits=int((signed == 0).sum()), predecessor_hits=int(block[:, 3+2*i].sum()),
                              mae=float(np.abs(residual).mean()), mean_signed_error=float(residual.mean()),
                              truth=describe(truth), prediction=describe(pred),
                              centered_prediction=describe(pred - block[:, 0]),
                              centered_truth=describe(truth - block[:, 0]),
                              rounded_error_histogram=dict(zip(map(int, keys), map(int, freq))))
            counts.update(hit_fractions(counts.get("rounded_error_histogram", {})))
            reports.append(counts)
    return reports


def paired(anchors):
    rows = []
    for a, b in ((0, 30), (30, 60), (0, 60)):
        left, right = anchors[a], anchors[b]
        expected = b-a
        if left.shape != right.shape or not np.all(right[:, 1] - left[:, 1] == expected):
            raise ValueError("paired truth failed to translate by exactly the chosen offset")
        for i, mode in enumerate(MODES):
            first = left[:, 2+2*i].astype(float)
            last = right[:, 2+2*i].astype(float)
            delta = last - first
            residual = delta - expected
            rows.append(dict(mode=mode, base_from=a, base_to=b, node_rounds=len(delta), expected_delta=expected,
                             predicted_delta=describe(delta), mean_translation_ratio=float(delta.mean()/expected),
                             translation_mae=float(np.abs(residual).mean()),
                             rounded_translation_hits=int((last.round() - first.round() == expected).sum()),
                             distance_hits_from=int((first.round() == left[:, 1]).sum()),
                             distance_hits_to=int((last.round() == right[:, 1]).sum()),
                             predecessor_hits_from=int(left[:, 3+2*i].sum()),
                             predecessor_hits_to=int(right[:, 3+2*i].sum())))
    return rows


def plots(rows, summary, arm, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(2, 3, sharex=True, sharey=True, figsize=(11, 6), layout="constrained")
    hist, hist_axes = plt.subplots(2, 3, sharex=True, sharey=True, figsize=(11, 6), layout="constrained")
    for col, (lo, hi) in enumerate(BASE_BINS):
        block = rows[(lo <= rows[:, 0]) & (rows[:, 0] <= hi)]
        subset = block[rng.choice(len(block), min(len(block), 6000), replace=False)]
        for i, mode in enumerate(MODES):
            ax, hx = axes[i, col], hist_axes[i, col]
            ax.scatter(subset[:, 1], subset[:, 2+2*i], s=3, alpha=.18, linewidths=0)
            ax.axline((0, 0), slope=1, linestyle="--", color="0.5", linewidth=.8)
            dist = next(r for r in summary if r["mode"] == mode and r["base"] == f"{lo}-{hi}")
            counts = dist["rounded_error_histogram"]
            hx.bar(list(counts), 100*np.array(list(counts.values()))/len(block), width=.95)
            hx.axvline(0, color="0.5", linestyle="--", linewidth=.8)
            if i == 0:
                ax.set_title(f"b = {lo}–{hi}")
                hx.set_title(f"b = {lo}–{hi}")
            if col == 0:
                ax.set_ylabel(f"{mode.replace('_', ' ')}\npredicted distance")
                hx.set_ylabel(f"{mode.replace('_', ' ')}\nnode-rounds (%)")
    fig.supxlabel("True distance")
    fig.suptitle(f"{arm} on val_id · up to 6,000 sampled node-rounds per base bin")
    hist.supxlabel("Rounded predicted distance minus true distance")
    hist.suptitle(f"{arm} on val_id · error distribution across all reachable non-source node-rounds")
    fig.savefig(out / f"{arm}-scatter.png", dpi=150)
    hist.savefig(out / f"{arm}-histogram.png", dpi=150)
    plt.close(fig)
    plt.close(hist)


def write_tables(report, out):
    original, histograms, comparisons = [], [], []
    for arm, res in report["arms"].items():
        for row in res["original"]:
            values = {"arm": arm}
            for key, value in row.items():
                if key == "rounded_error_histogram":
                    for error, count in value.items():
                        histograms.append(dict(arm=arm, mode=row["mode"], base=row["base"],
                                               rounded_error=int(error), count=count))
                elif isinstance(value, dict):
                    values.update({f"{key}_{stat}": number for stat, number in value.items()})
                else:
                    values[key] = value
            original.append(values)
        for row in res["paired"]:
            values = dict(arm=arm, **{k:v for k,v in row.items() if k != "predicted_delta"})
            values.update({f"predicted_delta_{k}": v for k,v in row["predicted_delta"].items()})
            comparisons.append(values)
    for name, rows in (("original", original), ("histograms", histograms), ("paired", comparisons)):
        path = out / f"{name}.csv"
        temporary = path.with_suffix(".csv.tmp")
        with temporary.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--probe", type=Path, default=PROBE_DIR)
    p.add_argument("--frozen-source", type=Path, default=FROZEN_G0_SOURCE)
    p.add_argument("--reference", type=Path, default=PROBE_DIR.parent / "g1/metrics.json")
    p.add_argument("--out", type=Path, default=PLAN / "stage1-smoke/local-extension/offset")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", default=32, type=int)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    data, batch_fn = g0_validation(args.cache, args.probe, args.frozen_source)
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    if reference["payload_sha256"] != data.meta["payload_sha256"] or reference["graphs"] != len(data):
        raise ValueError("unpaired validation cache")
    batches = DataLoader(data, batch_size=args.batch_size, shuffle=False, collate_fn=batch_fn)
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(split="val_id", graphs=len(data), payload_sha256=data.meta["payload_sha256"], device=args.device,
                  rounded_error_definition="round(predicted_distance) - true_distance, in original units; within-k is inclusive",
                  unit="reachable non-source node-rounds at t=1..H", arms={})
    for arm in ("A", "C"):
        model, checkpoint = load_g0(args.probe, arm, args.device, args.frozen_source)
        model.eval()
        if checkpoint != reference["checkpoints"][arm]:
            raise ValueError("checkpoint differs from the original G1 evaluation")
        original = []
        anchors = {b: [] for b in ANCHORS}
        for batch in batches:
            batch = batch.to(args.device)
            original.append(readout(model, batch))
            for base in ANCHORS:
                anchors[base].append(readout(model, at_base(batch, base)))
        original = np.concatenate(original)
        summary = errors(original)
        pairs = paired({b: np.concatenate(v) for b, v in anchors.items()})
        for row in summary:
            baseline = next(r for r in reference["rows"] if r["arm"] == arm and r["mode"] == row["mode"]
                            and r["axis"] in ("base", "overall") and r["bucket"] == row["base"])
            if baseline["node_rounds"] != row["node_rounds"]:
                raise ValueError("original G1 denominator differs")
            row["distance_hits_minus_g1"] = row["distance_hits"] - baseline["distance_hits"]
            row["predecessor_hits_minus_g1"] = row["predecessor_hits"] - baseline["predecessor_hits"]
        plots(original, summary, arm, args.out)
        report["arms"][arm] = dict(checkpoint=checkpoint, original=summary, paired=pairs)
    write(args.out / "metrics.json", report)
    write_tables(report, args.out)
    print("Saved", args.out, flush=True)


if __name__ == "__main__":
    main()
