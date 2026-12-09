"""Frozen-checkpoint val_id scores, paired translations and codebook read-side probes."""

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from stage1_data import CachedGraphs, WIDE_CACHE, WIDE_FORMAT, collate
from stage1_eval import array
from stage1_g1 import WIDE_BASE_BINS, BASE_BINS, evaluate, load_training_checkpoint
from stage1_head_comparison import paired_translation, translation
from stage1_model import distance_decision
from stage1_smoke import write


class EntropyRelation:
    """Accumulate moments of entropy (nats) and the signed mean-minus-mode gap (distance units)."""

    def __init__(self):
        self.totals = defaultdict(lambda: np.zeros(9, dtype=np.float64))

    def __call__(self, mode, out, selected):
        probability = out.distance_logits.float().softmax(-1)
        entropy = array(torch.special.entr(probability).sum(-1))[selected].astype(np.float64)
        gap = array(out.distance - distance_decision(out))[selected].astype(np.float64)
        norm = np.clip(entropy / math.log(probability.shape[-1]), 0., 1.)
        group = np.minimum((norm * 4).astype(int), 3)
        rows = (("all", np.ones(len(gap), dtype=bool)), ("[0,.25)", group == 0),
                ("[.25,.50)", group == 1), ("[.50,.75)", group == 2), ("[.75,1]", group == 3))
        for label, select in rows:
            h, g = entropy[select], gap[select]
            self.totals[mode, label] += (len(h), h.sum(), g.sum(), np.abs(g).sum(), h @ h, g @ g,
                                         h @ g, h @ np.abs(g), norm[select].sum())

    def rows(self):
        result = []
        for (mode, bucket), moments in self.totals.items():
            n, h, g, a, hh, gg, hg, ha, normalized = moments.tolist()
            def pearson(y, xy):
                if n < 2:
                    return None
                vx, vy = hh - h*h/n, gg - y*y/n
                if vx <= 1e-12 * max(1., hh) or vy <= 1e-12 * max(1., gg):
                    return None
                return float(np.clip((xy-h*y/n) / math.sqrt(vx*vy), -1., 1.))
            result.append(dict(mode=mode, normalized_entropy_bucket=bucket, node_rounds=int(n),
                               mean_entropy_nats=h/n if n else None,
                               mean_normalized_entropy=normalized/n if n else None,
                               mean_expected_minus_argmax=g/n if n else None,
                               mean_abs_expected_minus_argmax=a/n if n else None,
                               pearson_entropy_vs_signed_gap=pearson(g, hg),
                               pearson_entropy_vs_abs_gap=pearson(a, ha)))
        return result


def write_csv(path, rows, empty_header):
    fields = list(dict.fromkeys(key for row in rows for key in row)) or empty_header
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_contrasts(rows):
    native = {(r["axis"], r["bucket"]): r for r in rows if r["mode"] == "free_run"}
    result = []
    for row in rows:
        if not row["mode"].startswith("hard_read_") or row["axis"] not in ("overall", "base", "read_boundary"):
            continue
        control = native[row["axis"], row["bucket"]]
        n = row["node_rounds"]
        result.append(dict(mode=row["mode"], axis=row["axis"], bucket=row["bucket"], node_rounds=n,
                           native_distance_hits=control["distance_hits"], hard_distance_hits=row["distance_hits"],
                           native_predecessor_hits=control["predecessor_hits"],
                           hard_predecessor_hits=row["predecessor_hits"],
                           hard_minus_native_distance=(row["distance_hits"]-control["distance_hits"])/n if n else None,
                           hard_minus_native_predecessor=(row["predecessor_hits"]-control["predecessor_hits"])/n if n else None))
    return result


def error_histogram(rows):
    result = []
    for row in rows:
        previous = 0
        n = row["node_rounds"]
        for label, cumulative in (("0", row["distance_hits"]), ("1", row["within_1_hits"]),
                                  ("2", row["within_2_hits"]), ("3-5", row["within_5_hits"]), (">5", n)):
            count = cumulative - previous
            if count < 0:
                raise ValueError("non-monotonic cumulative error counts")
            result.append(dict(mode=row["mode"], axis=row["axis"], bucket=row["bucket"], node_rounds=n,
                               absolute_error_bin=label, count=count, fraction=count/n if n else None,
                               cumulative_count=cumulative, cumulative_fraction=cumulative/n if n else None))
            previous = cumulative
    return result


def loader(data, batch_size, max_batches):
    if max_batches is not None:
        data = Subset(data, range(min(len(data), batch_size * max_batches)))
    return DataLoader(data, batch_size=batch_size, shuffle=False, collate_fn=collate)


def evaluate_checkpoint(checkpoint, cache, out, device="cpu", batch_size=32, max_batches=None,
                        paired_test_shift=False):
    if batch_size < 1 or (max_batches is not None and max_batches < 1):
        raise ValueError("batch_size and max_batches must be positive")
    checkpoint, out = Path(checkpoint), Path(out)
    data = CachedGraphs(cache, "val_id")
    model, provenance = load_training_checkpoint(checkpoint, device, data)
    wide = data.meta["format"] == WIDE_FORMAT
    bins = WIDE_BASE_BINS if wide else BASE_BINS
    batches = loader(data, batch_size, max_batches)
    applicable = model.uses_codebook and model.config.arm in ("C0", "C")
    entropy = EntropyRelation() if applicable else None
    graphs, rows = evaluate(model, batches, device, base_bins=bins, hard_read=applicable,
                            observe_distribution=entropy)
    anchors = (0, 100 if wide else 60)
    paired = translation(model, batches, device, anchors=anchors)
    counts = {r["mode"]: r["node_rounds"] for r in rows if r["axis"] == "overall"}
    if graphs != len(batches.dataset) or any(r["node_rounds"] != counts[r["mode"]] for r in paired):
        raise ValueError("native and paired validation coverage differs")
    read_probe, distribution = read_contrasts(rows), entropy.rows() if entropy else []
    report = dict(split="val_id", graphs=graphs, available_graphs=len(data), full_split=graphs == len(data),
                  cache_format=data.meta["format"], payload_sha256=data.meta["payload_sha256"], checkpoint=provenance,
                  primary="argmax class or rounded regression; true reachable non-source node-rounds, 1..H",
                  signed_error="integer decision minus target; within_* includes both endpoints",
                  continuous="expectation for classification, raw distance for regression; original units",
                  anchors=list(anchors), paired_delta="high-base prediction minus low-base prediction on the same node-round",
                  read_probe_applicable=applicable,
                  hard_read_one_step="one field replaced at a native free boundary, keeping that native reach and hidden state",
                  hard_read_rollout="repeated hard distance swaps on an independent free trajectory; includes subsequent drift",
                  read_boundary="t>=2 excludes the common first round; hard-minus-native rates are signed fractions",
                  uncertainty="H(p) in nats, bins of H(p)/log(K); signed gap = E[d] - argmax in distance units",
                  g1=[r for r in rows if r["mode"] in ("teacher_forced", "free_run")],
                  paired=paired, read_probe=read_probe, entropy=distribution)
    report["error_histogram"] = error_histogram(report["g1"])
    out.mkdir(parents=True, exist_ok=True)
    write(out / "metrics.json", report)
    for name, key, empty in (("g1", "g1", ["mode"]), ("error-histogram", "error_histogram", ["mode"]),
                             ("paired-b", "paired", ["mode"]),
                             ("read-probe", "read_probe", ["mode", "axis", "bucket", "node_rounds"]),
                             ("entropy", "entropy", ["mode", "normalized_entropy_bucket", "node_rounds"])):
        write_csv(out / (name + ".csv"), report[key], empty)
    if paired_test_shift:
        if not wide:
            raise ValueError("the random-base test_id to fixed-base 100 shift diagnostic requires the wide cache")
        tests = [CachedGraphs(cache, split, wide=True) for split in ("test_id", "shift")]
        if len(tests[0]) != len(tests[1]) or not np.all(tests[1].index[:, 4] == 100):
            raise ValueError("test_id and b=100 shift must be paired and equal in size")
        loaders = [loader(test, batch_size, max_batches) for test in tests]
        measurements = paired_translation(model, zip(*loaders, strict=True), device)
        record = dict(checkpoint=provenance, graphs=len(loaders[0].dataset),
                      full_split=len(loaders[0].dataset) == len(tests[0]),
                      split_sha256={test.split: test.meta["payload_sha256"] for test in tests},
                      comparison="same test_id graph at its sampled base and at b=100; true delta=100-original base",
                      rows=measurements)
        write(out / "test-shift.json", record)
        write_csv(out / "test-shift.csv", measurements, ["mode", "direction"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=WIDE_CACHE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-batches", type=int, help="first N batches only for an explicitly marked smoke report")
    parser.add_argument("--paired-test-shift", action="store_true", help="also open test_id and shift after selection")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    report = evaluate_checkpoint(**vars(args))
    print(f"Saved {report['graphs']}/{report['available_graphs']} val_id graphs to {args.out}")


if __name__ == "__main__":
    main()
