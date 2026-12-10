"""Read-only PLAN-014 E10 evaluation. Only the six classification last.pt files see tests."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import torch

from stage1_codebook_eval import EntropyRelation, loader, read_contrasts, write_csv
from stage1_data import CachedGraphs, TEST_SPLITS, WIDE_CACHE
from stage1_eval import observation, array, with_fields
from stage1_frozen_audit import PLAN, HISTORY, TF_END
from stage1_frozen_hidden import run_hidden
from stage1_frozen_inject import run_injections
from stage1_frozen_rollout import run_rollout
from stage1_g1 import evaluate
from stage1_head_comparison import paired_translation
from stage1_model import LoopModel, ModelConfig
from stage1_smoke import write

REFERENCE = PLAN / "stage1-smoke/wide-codebook/cache-audit.json"
SPLITS = ("val_id", *TEST_SPLITS)
PROBES = ("test_id", "depth20")
CASES = [(cell, seed) for cell in ("A-cls", "C0-cls", "C-cls") for seed in (42, 1234)]


def load_data(cache, reference):
    splits = {}
    for name in SPLITS:
        data = CachedGraphs(cache, name, wide=True)
        expected = reference[name]
        if len(data) != expected["graphs"] or data.meta["payload_sha256"] != expected["payload_sha256"]:
            raise ValueError(f"{name}: full wide cache mismatch")
        splits[name] = data
    return splits


def load_model(path, cell, seed, reference, device, *, epoch, expected_sha=None, tf_only=False):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected_sha and digest != expected_sha:
        raise ValueError(f"{path}: historical checkpoint hash mismatch")
    weights = torch.load(path, map_location="cpu", weights_only=True)
    arm, kind = cell.split("-")
    expected = ModelConfig(arm=arm, dist_enc="scalar_fourier", layers_per_round=2,
                           distance_head_type="classification" if kind == "cls" else "regression",
                           readout_scale=1. if kind == "cls" else 100.)
    hashes = {k: reference[k]["payload_sha256"] for k in ("train", "val_id")}
    if (ModelConfig.from_checkpoint(weights["config"]) != expected or weights["seed"] != seed
            or weights["epoch"] != epoch or weights["split_payload_sha256"] != hashes
            or weights.get("tf_only", False) != tf_only
            or weights["teacher_forcing_steps"] != (6250 if tf_only else TF_END) or weights["batch_size"] != 32):
        raise ValueError(f"{path}: unexpected configuration, epoch, seed or cache")
    if tf_only and (cell not in ("A-cls", "C-cls") or path.name != "last.pt" or epoch != 10
                    or weights["selection"] != ["last.pt"] or weights["initial_lr"] != .001
                    or weights["teacher_forcing"] != "constant 1, explicit d/r only"
                    or weights["gradient_clipping"] != "fixed 1" or weights["epochs"] != 10
                    or weights["splits_opened"] != ["train", "val_id"]):
        raise ValueError(f"{path}: not the requested E10 explicit TF-only control")
    if path.name == "last.pt" and weights["scheduler"]["last_epoch"] != 6250:
        raise ValueError("E10 must be step 6250")
    model = LoopModel(expected)
    model.load_state_dict(weights["model"])
    return model.to(device).eval().requires_grad_(False), dict(
        file=path.name, sha256=digest, cell=cell, seed=seed, epoch=epoch, config=weights["config"],
        historical_val=weights["val_id"])


def read_probe(model, data, device, batch_size, out):
    entropy = EntropyRelation()
    graphs, rows = evaluate(model, loader(data, batch_size, None), device, hard_read=True,
                            observe_distribution=entropy)
    if graphs != len(data):
        raise ValueError("partial hard-read coverage")
    write_csv(out / "read-probe.csv", read_contrasts(rows), [])
    write_csv(out / "entropy.csv", entropy.rows(), [])


def compare_rounding(model, val, device, batch_size, out):
    counts = []
    for mode in ("teacher_forced", "free_run", "round_handoff"):
        n = correct = legal = 0
        for batch in loader(val, batch_size, None):
            batch = batch.to(device)
            x = batch.inputs
            state = model.initial_state(x)
            for t in range(1, int(batch.depth.max())+1):
                if mode == "teacher_forced":
                    state = with_fields(state, batch.target(t-1), model)
                output = model.step(x, state)
                state = output.state
                if mode == "round_handoff":
                    d, r, h = state
                    state = (d.round(), r, h)
                valid = x.valid & ~x.source & (batch.depth >= t)[:, None]
                obs = observation(output, batch.target(t), array(valid))
                n += int(obs["finite"].sum())
                correct += int((obs["exact"] & obs["finite"]).sum())
                legal += int((obs["pred_ok"] & obs["finite"]).sum())
        counts.append(dict(mode=mode, node_rounds=n, hits=correct, legal_hits=legal,
                           accuracy=correct/n, pred_legal=legal/n))
    write_csv(out / "rounding.csv", counts, [])


def historical_model(runs, cell, seed, reference, device):
    with (HISTORY / "checkpoints.tsv").open(encoding="utf8") as f:
        row, = (r for r in csv.DictReader(f, delimiter="\t") if r["cell"] == cell and int(r["seed"]) == seed)
    history = (HISTORY / "training" / f"{cell}-s{seed}.jsonl").read_text().splitlines()
    epoch = max(r["epoch"] for r in map(json.loads, history) if r["best_updated"])
    return load_model(runs / cell / f"seed-{seed}" / "best_id.pt", cell, seed, reference,
                      device, epoch=epoch, expected_sha=row["best_id_sha256"])


def audit_early(run, model, seed, val, device, batch_size, out):
    # Historical warmup embeds the previous best, and a partial E3 aggregate.
    # Neither is a per-step trace.
    path = run / "warmup.pt"
    warm = torch.load(path, map_location="cpu", weights_only=True)
    settings = warm["settings"]
    if (settings["seed"] != seed or ModelConfig.from_checkpoint(settings["config"]) != model.config
            or warm["global_step"] != TF_END or warm["epoch"] != 3 or warm["batches_done"] != 313
            or settings["split_payload_sha256"]["val_id"] != val.meta["payload_sha256"]):
        raise ValueError("wrong warmup snapshot")
    stats = {k: warm[k] for k in ("epoch_loss_sum", "epoch_max_norm", "epoch_clipped_steps",
                                  "epoch_measured_steps", "global_step")}
    stats["file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    embedded = warm.get("best_checkpoint")
    stats["embedded_epoch"] = embedded["epoch"] if embedded else None
    if embedded and embedded["epoch"] == 2:
        model.load_state_dict(embedded["model"])
        run_rollout(model, val, device, batch_size, out / "E2-val")
    model.load_state_dict(warm["model"])
    stats["at_1563"] = run_rollout(model, val, device, batch_size, out / "step1563-val")
    write(out / "warmup-audit.json", stats)


@torch.inference_mode()
def run_case(cell, seed, data, reference, args, out):
    run = args.runs / cell / f"seed-{seed}"
    device, batch = args.device, args.batch_size
    model, provenance = load_model(run / "last.pt", cell, seed, reference, device, epoch=10)
    summaries = {}
    for split, dataset in data.items():
        print(cell, seed, split, flush=True)
        target = out / split
        summary = run_rollout(model, dataset, device, batch, target)
        if summary["overall"]["distance_nodes"] != reference[split]["denominators"]["node_rounds"]:
            raise ValueError(f"{split}: incorrect G1 denominator")
        summaries[split] = summary
        if split in PROBES:
            run_injections(model, dataset, device, batch, target)
        if split in ("val_id", *PROBES) and model.config.arm in ("C0", "C"):
            read_probe(model, dataset, device, batch, target)
    pairs = zip(loader(data["test_id"], batch, None), loader(data["shift"], batch, None), strict=True)
    write_csv(out / "test-shift.csv", paired_translation(model, pairs, device), [])
    val = data["val_id"]
    if cell == "C-cls":
        run_hidden(model, val, data["test_id"], data["depth20"], device, batch, out)
    if (cell, seed) in (("C0-cls", 1234), ("A-cls", 1234)):
        old, meta = historical_model(args.runs, cell, seed, reference, device)
        expected = 1 if cell == "C0-cls" else 8
        if meta["epoch"] != expected:
            raise ValueError("wrong historical ID snapshot")
        meta["summary"] = run_rollout(old, val, device, batch, out / f"E{expected}-val")
        write(out / "historical-id.json", meta)
    audit_early(run, model, seed, val, device, batch, out)
    write(out / "done.json", dict(checkpoint=provenance, summaries=summaries,
                                  batch_size=batch, device=device, torch_version=str(torch.__version__)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=PLAN.parent / "tmp/plan014-wide-full")
    parser.add_argument("--cache", type=Path, default=WIDE_CACHE)
    parser.add_argument("--out", type=Path, default=PLAN.parent / "tmp/plan014-frozen")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cell", choices=["A-cls", "C0-cls", "C-cls", "C-reg"])
    parser.add_argument("--seed", type=int, choices=[42, 1234])
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if args.batch_size <= 0:
        parser.error("batch size must be positive")
    reference = json.loads(REFERENCE.read_text(encoding="utf8"))["splits"]
    args.out.mkdir(exist_ok=True, parents=True)
    if args.cell == "C-reg":
        val = CachedGraphs(args.cache, "val_id", wide=True)
        if val.meta["payload_sha256"] != reference["val_id"]["payload_sha256"]:
            raise ValueError("val_id mismatch")
        for seed in ([args.seed] if args.seed else [42, 1234]):
            model, meta = historical_model(args.runs, "C-reg", seed, reference, args.device)
            dst = args.out / f"C-reg-s{seed}"
            dst.mkdir(exist_ok=True)
            with torch.inference_mode():
                compare_rounding(model, val, args.device, args.batch_size, dst)
            write(dst / "done.json", meta)
        return
    data = load_data(args.cache, reference)
    for cell, seed in CASES:
        if (args.cell and args.cell != cell) or (args.seed and args.seed != seed):
            continue
        dst = args.out / f"{cell}-s{seed}"
        if dst.exists():
            meta = json.loads((dst / "done.json").read_text(encoding="utf8"))
            path = args.runs / cell / f"seed-{seed}" / "last.pt"
            if meta["checkpoint"]["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError(f"{dst}: changed checkpoint, use a fresh output root")
            print(f"Already published: {dst}")
            continue
        with tempfile.TemporaryDirectory(dir=args.out) as tmp:
            stage = Path(tmp) / "case"
            stage.mkdir()
            run_case(cell, seed, data, reference, args, stage)
            stage.rename(dst)


if __name__ == "__main__":
    main()
