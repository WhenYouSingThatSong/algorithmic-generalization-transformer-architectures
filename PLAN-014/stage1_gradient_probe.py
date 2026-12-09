"""Paired clean A/C diagnostics on exactly the original sixteen training graphs."""

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
from statistics import median

import torch

from stage1_data import CachedGraphs, DEFAULT_CACHE, SEED_START, collate, make_example
from stage1_model import LoopModel, ModelConfig
from stage1_smoke import write
from stage1_train import optimizer_for, save_checkpoint, train_update, validation


SEED = 42
LR = .001
MILESTONES = (1, 25, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800)
SNAPSHOTS = (200, 400, 500, 650, 800)
SCHEDULE = ("Original 200-step AdamW warmup/cosine. Diagnostic steps 201-500 restart "
            "a 300-step warmup/cosine at the same peak LR, retaining AdamW moments.")


def fixed_batch(cache, device):
    seeds = list(range(SEED_START["train"], SEED_START["train"] + 16))
    if (cache / "train.npz").exists():
        graphs = CachedGraphs(cache, "train")[:16]
    else:
        graphs = [make_example("train", seed) for seed in seeds]
    batch = collate(graphs)
    if batch.seeds.tolist() != seeds:
        raise ValueError(f"expected sixteen cached graphs with seeds {seeds[0]}..{seeds[-1]}")
    return batch.to(device)


def norm_stats(rows):
    norms = [row["preclip_norm"] for row in rows]
    return dict(preclip_median=median(norms), preclip_peak=max(norms),
                clipped_fraction=sum(x > 1.0 for x in norms) / len(norms))


def case_name(config):
    arm = "C" if config.arm == "C" else f"A-{config.feedback_grad}"
    enc = config.dist_enc
    if enc == "scalar_fourier":
        enc += f"-f{config.fourier_max_frequency:g}"
    return f"{arm}_{enc}_L{config.layers_per_round}"


def probe_weight_root(out):
    key = hashlib.sha256(str(out.resolve()).encode()).hexdigest()[:16]
    return Path(__file__).resolve().parents[1] / "tmp" / "stage1-gradient-probe" / key


def probe_model(config, device, initial_bias_shift=0.):
    model = LoopModel(config).to(device)
    if initial_bias_shift:
        with torch.no_grad():
            model.distance_head[-1].bias.add_(initial_bias_shift)
    return model


@torch.no_grad()
def terminal_raw_readout(model, batch):
    """Track the pre-clamp head on the same terminal nodes used for accuracy."""
    rows = []
    def observe(module, args, value):
        rows.append(value.detach().squeeze(-1))

    token = model.distance_head.register_forward_hook(observe)
    values = []
    try:
        for t, _ in enumerate(model.rollout(batch.inputs, int(batch.depth.max())), 1):
            _, reached, _ = batch.target(t)
            mask = (batch.depth == t)[:, None] & batch.inputs.valid & ~batch.inputs.source & reached
            values.append(rows.pop()[mask])
    finally:
        token.remove()
    pooled = torch.cat(values)
    return dict(raw_negative=int((pooled < 0).sum()), raw_nodes=pooled.numel(),
                raw_min=float(pooled.min()), raw_max=float(pooled.max()))


def run_case(config, batch, device, out, weight_root, steps, initial_bias_shift=0., reference=None):
    name = case_name(config)
    if initial_bias_shift:
        name += f"_initbias{initial_bias_shift:g}"
    path = out / f"{name}.json"
    weights = weight_root / name
    weights.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    model = probe_model(config, device, initial_bias_shift)
    frequencies = (model.frequencies.detach().cpu().double() / (2 * math.pi)).tolist()
    settings = dict(config=asdict(config), seed=SEED, initial_lr=LR, clip_limit=1.,
                    schedule=SCHEDULE, graph_seeds=batch.seeds.tolist(), depths=batch.depth.tolist(),
                    device=str(device), torch=str(torch.__version__),
                    frequencies_cycles_per_100_units=frequencies if config.dist_enc == "scalar_fourier" else [],
                    source_sha256={f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                                   for f in ("stage1_model.py", "stage1_train.py", "stage1_data.py")})
    if initial_bias_shift:
        settings["initial_distance_head_bias_shift_raw_units"] = initial_bias_shift
    report = dict(settings=settings, case=name, updates=[], milestones=[], failure=None)
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old["settings"] != settings:
            raise ValueError(f"{path} was generated with different settings or source; choose a fresh --out")
        if len(old["updates"]) >= steps or old["failure"]:
            print(f"{name} reusing {path}", flush=True)
            return

    candidates = [p for p in weights.glob("step-*.pt") if int(p.stem.split("-")[1]) <= steps]
    if reference is not None:
        base = probe_weight_root(reference) / name / "step-500.pt"
        if not base.is_file():
            raise FileNotFoundError(base)
        candidates.append(base)
    start = 0
    if candidates:
        resume = max(candidates, key=lambda p: int(p.stem.split("-")[1]))
        checkpoint = torch.load(resume, map_location="cpu", weights_only=True)
        report = checkpoint["report"]
        if report["settings"] != settings or report["case"] != name or len(report["updates"]) != int(resume.stem[5:]):
            raise ValueError(f"incompatible checkpoint {resume}")
        model.load_state_dict(checkpoint["model"])
        start = len(report["updates"])
        rng.setstate(checkpoint["slack_rng"])
        print(f"{name} resuming from {start} steps", flush=True)
    opt, scheduler = optimizer_for(model, LR, 300 if start > 200 else 200)
    if candidates:
        opt.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        del checkpoint
        write(path, report)
    if steps > 500:
        report["schedule_after_500"] = "At step 501 restart a 300-step warmup/cosine, retaining AdamW moments."
        if not start:
            report["initial_readout"] = terminal_raw_readout(model, batch)
    for step in range(start + 1, steps + 1):
        if step in (201, 501):
            continuation, scheduler = optimizer_for(model, LR, 300)
            continuation.state = opt.state
            opt = continuation
        slack = rng.randint(2, 6)
        lr = opt.param_groups[0]["lr"]
        try:
            loss, preclip = train_update(model, batch, opt, scheduler, slack)
        except RuntimeError as err:
            if "non-finite" not in str(err).lower():
                raise
            report["failure"] = dict(step=step, reason=str(err))
            write(path, report)
            print(name, report["failure"], flush=True)
            return
        if not (math.isfinite(loss) and math.isfinite(preclip)):
            report["failure"] = dict(step=step, reason="nonfinite loss or gradient")
            write(path, report)
            print(name, report["failure"], flush=True)
            return
        update = dict(step=step, loss=loss, preclip_norm=preclip, lr=lr, slack=slack)
        report["updates"].append(update)
        if step in MILESTONES:
            metrics = validation(model, [batch], device)
            row = dict(**update, **metrics, **norm_stats(report["updates"]),
                       scope="original_200_step_budget" if step == 200 else "diagnostic",
                       accuracy_thresholds_met=min(metrics["distance_accuracy"], metrics["legal_pred"]) >= .99)
            if steps > 500:
                row.update(terminal_raw_readout(model, batch))
            report["milestones"].append(row)
            print(name, json.dumps(row, allow_nan=False), flush=True)
            if step in SNAPSHOTS:
                save_checkpoint(weights / f"step-{step}.pt",
                                dict(report=report, model=model.state_dict(), optimizer=opt.state_dict(),
                                     scheduler=scheduler.state_dict(), slack_rng=rng.getstate()))
            write(path, report)


def summarize(out):
    rows = []
    for path in sorted(out.glob("*_L*.json")):
        case = json.loads(path.read_text(encoding="utf-8"))
        for row in case["milestones"]:
            entry = dict(case=case["case"], **row)
            # Archived trajectories used "gate" for every arm at the 200-step budget.
            if entry["scope"] == "original_200_step_gate":
                entry["scope"] = "original_200_step_budget"
            rows.append(entry)
    if rows:
        tmp = out / "summary.csv.tmp"
        with tmp.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, out / "summary.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, choices=(200, 400, 500, 800), default=200)
    p.add_argument("--reference-500", type=Path, help="read the matching baseline snapshot from this prior probe")
    p.add_argument("--initial-bias-shift", type=float, default=0., help="diagnostic offset in raw distance units")
    p.add_argument("--arms", nargs="+", choices=("A-ste", "A-detach", "C"), default=["A-ste", "A-detach", "C"])
    p.add_argument("--encodings", nargs="+", choices=("scalar", "scalar_fourier"), default=["scalar", "scalar_fourier"])
    p.add_argument("--layers", nargs="+", type=int, choices=(1, 2), default=[1, 2])
    p.add_argument("--fourier-max-frequency", type=float, default=8.)
    p.add_argument("--summarize", action="store_true", help="only rebuild the CSV from existing case logs")
    args = p.parse_args()
    if args.summarize:
        summarize(args.out)
        return
    if not math.isfinite(args.fourier_max_frequency) or args.fourier_max_frequency <= 0:
        p.error("--fourier-max-frequency must be positive and finite")
    if not math.isfinite(args.initial_bias_shift):
        p.error("--initial-bias-shift must be finite")
    if args.reference_500 and (args.steps <= 500 or args.reference_500.resolve() == args.out.resolve()):
        p.error("--reference-500 requires an extended run in a separate output directory")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True, exist_ok=True)
    weight_root = probe_weight_root(args.out)
    batch = fixed_batch(args.cache, args.device)
    for enc in args.encodings:
        for layers in args.layers:
            for arm in args.arms:
                cfg = ModelConfig(arm=arm.split("-")[0], dist_enc=enc, layers_per_round=layers,
                                  d_model=256, n_heads=4, ffn_mult=4,
                                  feedback_grad="detach" if arm == "A-detach" else "ste",
                                  fourier_max_frequency=args.fourier_max_frequency if enc == "scalar_fourier" else 8.)
                run_case(cfg, batch, args.device, args.out, weight_root, args.steps,
                         args.initial_bias_shift, args.reference_500)
                summarize(args.out)


if __name__ == "__main__":
    main()
