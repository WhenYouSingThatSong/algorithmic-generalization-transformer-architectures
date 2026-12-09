"""Score frozen probe or training checkpoints under clean teacher forcing and free runs on val_id."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import torch
from torch.utils.data import DataLoader

from stage1_data import CachedGraphs, DEFAULT_CACHE, collate
from stage1_eval import array, observation, rate, with_fields
from stage1_gradient_probe import case_name, probe_weight_root
from stage1_model import LoopModel, ModelConfig, distance_decision
from stage1_smoke import write


PLAN = Path(__file__).resolve().parent
PROBE_DIR = PLAN / "stage1-smoke" / "g0-g1" / "g0"
FROZEN_G0_SOURCE = PLAN.parent / "tmp" / "plan014-g0-source-v1"
BASE_BINS = ((0, 19), (20, 39), (40, 60))
WIDE_BASE_BINS = ((0, 39), (40, 79), (80, 115))


def base_bins_for(batches):
    from stage1_data import WIDE_FORMAT
    dataset = getattr(batches, "dataset", None)
    while dataset is not None:
        if hasattr(dataset, "meta"):
            return WIDE_BASE_BINS if dataset.meta["format"] == WIDE_FORMAT else BASE_BINS
        dataset = getattr(dataset, "dataset", None)
    # In-memory fixtures have no cache provenance. Callers can supply explicit bins.
    if isinstance(batches, (tuple, list)) and any(b.inputs.base.max().item() > 60 for b in batches):
        return WIDE_BASE_BINS
    return BASE_BINS


def add_observation(counts, result, groups):
    for group, selected in groups.items():
        eligible = result["finite"] & selected
        counts[group].update(node_rounds=int(eligible.sum()),
                             distance_hits=int((eligible & result["exact"]).sum()),
                             continuous_rounded_hits=int((eligible & result["continuous_rounded_exact"]).sum()),
                             continuous_abs_error_sum=float(result["continuous_absolute_error"][eligible].sum(dtype=np.float64)),
                             predecessor_hits=int((eligible & result["pred_ok"]).sum()))
        for k in (1, 2, 5):
            counts[group][f"within_{k}_hits"] += int((eligible & (result["absolute_error"] <= k)).sum())
        signed = (result["guessed"] - result["d"])[eligible]
        bins = np.searchsorted((-5, -2, -1, 0, 1, 2, 3, 6), signed, side="right")
        labels = ("lt_m5", "m5_to_m3", "m2", "m1", "zero", "p1", "p2", "p3_to_p5", "gt_p5")
        counts[group].update({f"error_{label}": int(n) for label, n in
                              zip(labels, np.bincount(bins, minlength=len(labels)))})


def hard_distance_state(model, inputs, output):
    field = model.fields_from_distance(distance_decision(output))
    field = torch.where((inputs.valid & ~inputs.source).unsqueeze(-1), field, output.state[0])
    return field, output.state[1], output.state[2]


@torch.no_grad()
def evaluate(model, batches, device, *, base_bins=None, hard_read=False, observe_distribution=None):
    model.eval()
    modes = ["teacher_forced", "free_run"] + (["hard_read_one_step", "hard_read_rollout"] if hard_read else [])
    totals = {mode: defaultdict(Counter) for mode in modes}
    base_bins = base_bins or base_bins_for(batches)
    graphs = 0
    for batch in batches:
        batch = batch.to(device)
        x = batch.inputs
        graphs += len(batch.depth)
        h = array(batch.depth)
        bases = array(x.base)[:, None]
        by_base = {("base", f"{lo}-{hi}"): (lo <= bases) & (bases <= hi) for lo, hi in base_bins}
        valid = array(x.valid & ~x.source)
        free = model.initial_state(x)
        forced = free
        hard = free
        one_step_start = free
        previous = batch.target(0)
        for t in range(1, int(h.max()) + 1):
            target = batch.target(t)
            forced_out = model.step(x, with_fields(forced, previous, model))
            free_out = model.step(x, free)
            forced, free = forced_out.state, free_out.state
            prev_d, prev_r = array(previous[0]), array(previous[1])
            delta = prev_d - array(target[0])
            active = valid & (h >= t)[:, None]
            groups = {
                ("overall", "all"): True, **by_base,
                ("update", "first_reached"): ~prev_r,
                ("update", "strict_improvement"): prev_r & (delta > 0),
                ("update", "unchanged"): prev_r & (delta == 0),
                ("improvement_size", "1"): prev_r & (delta == 1),
                ("improvement_size", "2"): prev_r & (delta == 2),
                ("improvement_size", "3+"): prev_r & (delta >= 3),
            }
            outputs = [("teacher_forced", forced_out), ("free_run", free_out)]
            if hard_read:
                swapped = model.step(x, one_step_start) if t > 1 else free_out
                hard_out = model.step(x, hard) if t > 1 else free_out
                one_step_start = hard_distance_state(model, x, free_out)
                hard = hard_distance_state(model, x, hard_out)
                outputs.extend((("hard_read_one_step", swapped), ("hard_read_rollout", hard_out)))
                groups[("read_boundary", "t>=2")] = t >= 2
            for mode, out in outputs:
                result = observation(out, target, active)
                add_observation(totals[mode], result, groups)
                if observe_distribution is not None and mode in ("free_run", "teacher_forced"):
                    observe_distribution(mode, out, result["finite"])
            previous = target
    rows = []
    for mode, groups in totals.items():
        for (axis, bucket), c in groups.items():
            n = c["node_rounds"]
            rows.append(dict(mode=mode, axis=axis, bucket=bucket, **c,
                             distance_accuracy=rate(c["distance_hits"], n),
                             continuous_rounded_accuracy=rate(c["continuous_rounded_hits"], n),
                             continuous_mae=rate(c["continuous_abs_error_sum"], n),
                             **{f"within_{k}_fraction": rate(c[f"within_{k}_hits"], n) for k in (1, 2, 5)},
                             legal_predecessor=rate(c["predecessor_hits"], n)))
    return graphs, rows


def verified_source(filename, digest, frozen_source):
    current = PLAN / filename
    if hashlib.sha256(current.read_bytes()).hexdigest() == digest:
        return current
    archived = Path(frozen_source) / filename
    if not archived.is_file():
        raise ValueError(f"missing matching archived G0 source: {archived}")
    if hashlib.sha256(archived.read_bytes()).hexdigest() != digest:
        raise ValueError(f"archived G0 source checksum mismatch: {archived}")
    return archived


def frozen_module(filename, digests, frozen_source):
    source = verified_source(filename, digests[filename], frozen_source)
    name = f"_plan014_{source.stem}_{digests[filename]}"
    module = ModuleType(name)
    # Archived batching code locates graph_data.py/simulator.py relative to __file__
    # and verifies their combined hash against the original cache header.
    module.__file__ = str(PLAN / filename)
    sys.modules[name] = module
    exec(compile(source.read_bytes(), str(source), "exec"), module.__dict__)
    return module


def verified_model_classes(digests, frozen_source):
    for filename in ("stage1_data.py", "stage1_train.py"):
        verified_source(filename, digests[filename], frozen_source)
    model = frozen_module("stage1_model.py", digests, frozen_source)
    return model.ModelConfig, model.LoopModel


def g0_validation(cache, probe, frozen_source):
    """Load G0's original val_id payload with the recorded reader and collator."""
    manifest = json.loads((probe / "A-ste_scalar_fourier-f8_L2.json").read_text(encoding="utf-8"))
    data_module = frozen_module("stage1_data.py", manifest["settings"]["source_sha256"], frozen_source)
    data = data_module.CachedGraphs(cache, "val_id")
    # The original 1,000-graph G1 reference (stage1-smoke/g0-g1/g1/metrics.json).
    if data.meta["payload_sha256"] != "3f5f2f2640de1e49baf4cd073957be7db15605b76768c55b2d47348536bdaec2":
        raise ValueError("historical G0 requires the original val_id payload")
    return data, data_module.collate


def load_g0(probe, arm, device, frozen_source=FROZEN_G0_SOURCE):
    name = {"A": "A-ste_scalar_fourier-f8_L2", "C": "C_scalar_fourier-f8_L2"}[arm]
    path = probe_weight_root(probe) / name / "step-800.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    trajectory = checkpoint["report"]
    saved = json.loads((probe / f"{name}.json").read_text(encoding="utf-8"))
    settings = trajectory["settings"]
    config_class, model_class = verified_model_classes(settings["source_sha256"], frozen_source)
    cfg = config_class.from_checkpoint(settings["config"])
    if (saved != trajectory or trajectory["case"] != name or case_name(cfg) != name
            or not cfg.nonnegative_output or cfg.distance_clamp_grad != "ste"
            or len(trajectory["updates"]) != 800 or trajectory["milestones"][-1]["step"] != 800
            or trajectory["failure"] is not None or settings.get("initial_distance_head_bias_shift_raw_units", 0.) != 0.):
        raise ValueError(f"incompatible G0 snapshot: {path}")
    model = model_class(cfg)
    model.load_state_dict(checkpoint["model"])
    return model.to(device), dict(case=name, step=800, seed=settings["seed"],
                                  config=settings["config"], sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def load_training_checkpoint(path, device, data):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if weights.get("split_payload_sha256", {}).get("val_id") != data.meta["payload_sha256"]:
        raise ValueError("checkpoint and G1 val_id payload hashes differ")
    cfg = ModelConfig.from_checkpoint(weights["config"])
    model = LoopModel(cfg)
    model.load_state_dict(weights["model"])
    label = dict(file=path.name, epoch=weights["epoch"], seed=weights["seed"], config=weights["config"],
                 sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return model.to(device), label


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--probe", type=Path, help="directory containing paired G0 probe reports")
    source.add_argument("--checkpoint", type=Path, help="training checkpoint, e.g. a run's best_id.pt")
    p.add_argument("--out", type=Path)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--frozen-source", type=Path, default=FROZEN_G0_SOURCE)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    probe = args.probe or PROBE_DIR
    data, batch_fn = ((CachedGraphs(args.cache, "val_id"), collate) if args.checkpoint
                      else g0_validation(args.cache, probe, args.frozen_source))
    batches = DataLoader(data, batch_size=args.batch_size, collate_fn=batch_fn, shuffle=False)
    out_dir = args.out or ((args.checkpoint.parent if args.checkpoint else probe.parent) / "g1")
    report = dict(split=data.split, graphs=len(data), payload_sha256=data.meta["payload_sha256"],
                  unit="reachable non-source node-rounds, 1 <= t <= each graph's H",
                  distance="argmax(class logits) for classification or round(d_hat_t) for regression; compare at t",
                  continuous_metrics="classifier expected distance or regression scalar, evaluated in original units",
                  within_k="absolute error of the primary distance decision <= k, k in {1, 2, 5}",
                  predecessor="argmax belongs to the optimal parent set at t",
                  teacher_forced="true previous fields at every round with hidden state from this branch",
                  improvement_size="delta_(t-1) minus delta_t, on previously reached strictly improving nodes",
                  checkpoints={}, rows=[])
    if args.checkpoint:
        models = [load_training_checkpoint(args.checkpoint, args.device, data)]
    else:
        models = (load_g0(probe, arm, args.device, args.frozen_source) for arm in ("A", "C"))
    for model, checkpoint in models:
        arm = checkpoint["config"]["arm"]
        graphs, rows = evaluate(model, batches, args.device)
        if graphs != len(data):
            raise RuntimeError("incomplete validation pass")
        report["checkpoints"][arm] = checkpoint
        report["rows"].extend(dict(arm=arm, **row) for row in rows)
        print(arm, [row for row in rows if row["axis"] == "overall"], flush=True)
    write(out_dir / "metrics.json", report)
    tmp = out_dir / "metrics.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(report["rows"][0]))
        writer.writeheader()
        writer.writerows(report["rows"])
    tmp.replace(out_dir / "metrics.csv")


if __name__ == "__main__":
    main()
