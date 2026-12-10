"""PLAN-014 extra seeds: the seven weights per seed on top of the frozen protocol.

User-authorised extension (five seeds x five clean baselines + two TF-only
controls). Each job is resumable: training is skipped when ``last.pt`` passes the
same checks the frozen handoff uses, diagnostics are skipped when present.

Run one process per GPU with a static shard::

    CUDA_VISIBLE_DEVICES=6 python -B PLAN-014/stage1_extra.py --shard 0 --shards 3
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PLAN = HERE.parent
WIDE_CACHE = PLAN / "tmp/plan014-stage1-wide-cache"
OLD_RUNS = PLAN / "tmp/plan014-wide-full"
TF_ROOTS = PLAN / "tmp/plan014-extra-tf"
CLEAN = (("A-cls", "A", "classification", 1.0), ("C0-cls", "C0", "classification", 1.0),
         ("C-cls", "C", "classification", 1.0), ("A-reg", "A", "regression", 100.0),
         ("C-reg", "C", "regression", 100.0))
TF = (("A-cls", "A"), ("C-cls", "C"))


def log(message):
    print(message, flush=True)


def checkpoint_ok(run, seed, arm, head, tf_only):
    last = run / "last.pt"
    if not last.is_file():
        return False
    import torch
    ck = torch.load(last, map_location="cpu", weights_only=True)
    states = ck["optimizer"]["state"]
    ok = (ck["epoch"] == 10 and ck["seed"] == seed and ck["config"]["arm"] == arm
          and ck["config"]["distance_head_type"] == head and ck["scheduler"]["last_epoch"] == 6250
          and bool(ck["model"]) and bool(ck["optimizer"]["param_groups"]) and bool(states)
          and all({"exp_avg", "exp_avg_sq", "step"} <= s.keys() for s in states.values()))
    if tf_only:
        ok = ok and bool(ck.get("tf_only"))
    return ok


def diagnostics(args, run, checkpoint):
    out = run / "val-diagnostics"
    if out.exists():
        return True
    command = [sys.executable, "-B", str(HERE / "stage1_codebook_eval.py"),
               "--checkpoint", str(checkpoint), "--cache", str(args.cache),
               "--out", str(out), "--batch-size", "32", "--device", "cuda"]
    return subprocess.run(command, check=False).returncode == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--cache", type=Path, default=WIDE_CACHE)
    parser.add_argument("--clean-runs", type=Path, default=OLD_RUNS)
    parser.add_argument("--tf-runs", type=Path, default=TF_ROOTS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--only", choices=("clean", "tf"), help="Restrict to one recipe.")
    args = parser.parse_args()
    if args.shards < 1 or not 0 <= args.shard < args.shards:
        parser.error("shard must be in [0, shards)")
    import torch
    from stage1_data import CachedGraphs
    from stage1_model import ModelConfig
    from stage1_train import fit
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    train = CachedGraphs(args.cache, "train", wide=True)
    if len(train) != 20000:
        raise ValueError(f"unexpected train cache: {len(train)}")
    jobs = []
    if args.only != "tf":
        jobs += [("clean", cell, seed) for seed in args.seeds for cell, *_ in CLEAN]
    if args.only != "clean":
        jobs += [("tf", cell, seed) for seed in args.seeds for cell, *_ in TF]
    mine = jobs[args.shard::args.shards]
    log(f"shard {args.shard}/{args.shards}: {len(mine)} of {len(jobs)} jobs")
    for kind, cell, seed in mine:
        arm, kindname = cell.split("-")
        if kind == "clean":
            head = {"cls": "classification", "reg": "regression"}[kindname]
            scale = 1.0 if kindname == "cls" else 100.0
            run = args.clean_runs / cell / f"seed-{seed}"
            if not checkpoint_ok(run, seed, arm, head, False):
                if (run / "last.pt").exists() or (run / "training.jsonl").exists():
                    log(f"SKIP dirty {cell}-s{seed}: existing incomplete output {run}")
                    continue
                config = ModelConfig(arm=arm, layers_per_round=2, distance_head_type=head,
                                     dist_enc="scalar_fourier", feedback_grad="detach",
                                     num_distance_classes=144, readout_scale=scale)
                log(f"train clean {cell}-s{seed} -> {run}")
                fit(args.cache, run, config, seed, 10, 32, .001, args.device, teacher_forcing_steps=1563)
                if not checkpoint_ok(run, seed, arm, head, False):
                    log(f"FAIL checkpoint {cell}-s{seed}")
                    continue
            if not diagnostics(args, run, run / "best_id.pt"):
                log(f"FAIL diagnostics {cell}-s{seed}")
                continue
            log(f"done clean {cell}-s{seed}")
        else:
            head = "classification"
            run = args.tf_runs / cell / f"seed-{seed}"
            if not checkpoint_ok(run, seed, arm, head, True):
                if (run / "last.pt").exists() or (run / "training.jsonl").exists():
                    log(f"SKIP dirty {cell}-s{seed}: existing incomplete output {run}")
                    continue
                config = ModelConfig(arm=arm, layers_per_round=2, distance_head_type=head,
                                     dist_enc="scalar_fourier", feedback_grad="detach",
                                     num_distance_classes=144, readout_scale=1.0)
                log(f"train tf {cell}-s{seed} -> {run}")
                fit(args.cache, run, config, seed, 10, 32, .001, args.device, tf_only=True)
                steps = list((run / "steps.jsonl").open())
                if len(steps) != 6250 or not checkpoint_ok(run, seed, arm, head, True):
                    log(f"FAIL tf checkpoint {cell}-s{seed}")
                    continue
            if not diagnostics(args, run, run / "last.pt"):
                log(f"FAIL diagnostics {cell}-s{seed}")
                continue
            log(f"done tf {cell}-s{seed}")
    log("shard finished")


if __name__ == "__main__":
    main()