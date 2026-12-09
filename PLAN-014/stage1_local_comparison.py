"""Small, matched PLAN-014 experiments on train and val_id only."""

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from stage1_data import CachedGraphs, DEFAULT_CACHE, collate
from stage1_g1 import evaluate
from stage1_gradient_probe import LR, SEED
from stage1_model import LoopModel, ModelConfig
from stage1_smoke import write
from stage1_train import optimizer_for, teacher_probability, train_update, validation


PLAN = Path(__file__).resolve().parent
DEFAULT_OUT = PLAN / "stage1-smoke" / "local-extension"


def batches_from_pool(pool_size, steps, batch_size, seed):
    """Shuffle each full pass, taking the same sequence for paired A and C."""
    if pool_size % batch_size:
        raise ValueError("the pilot uses full batches and whole pool permutations")
    generator = torch.Generator().manual_seed(seed)
    emitted = 0
    while emitted < steps:
        for batch in torch.randperm(pool_size, generator=generator).split(batch_size):
            yield batch.tolist()
            emitted += 1
            if emitted == steps:
                return


def run_case(experiment, arm, feedback, scale, adaptive, pool, train, val, args):
    cfg = ModelConfig(arm=arm, feedback_grad=feedback, readout_scale=scale,
                      dist_enc="scalar_fourier", layers_per_round=2)
    pilot = experiment == "pilot"
    name = f"{arm}-{feedback}-x{scale:g}-" + (f"pool{pool}" if pilot else
                                              ("median" if adaptive else "fixed"))
    path = args.out / experiment / (name + ".json")
    warmup = args.teacher_steps if pilot else 0
    files = ["stage1_local_comparison.py", "stage1_model.py", "stage1_train.py", "stage1_data.py"]
    settings = dict(experiment=experiment, config=asdict(cfg), seed=SEED, device=args.device,
                    torch_version=str(torch.__version__), precision=torch.get_float32_matmul_precision(),
                    steps=args.steps, batch_size=16, pool_size=pool, initial_lr=LR,
                    teacher_steps=warmup, clip="running_median" if adaptive else "fixed_1",
                    train_hash=train.meta["payload_sha256"],
                    val_id_hash=val.meta["payload_sha256"] if pilot else None,
                    source_sha256={f: hashlib.sha256((PLAN / f).read_bytes()).hexdigest() for f in files})
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old["settings"] != settings:
            raise ValueError(f"incompatible earlier experiment at {path}; choose a fresh --out")
        print(f"reuse {path.name}", flush=True)
        return old
    torch.manual_seed(SEED)
    model = LoopModel(cfg).to(args.device)
    opt, scheduler = optimizer_for(model, LR, args.steps)
    rng, tf_rng = random.Random(SEED), random.Random(SEED + 1)
    history = [] if adaptive else None
    indices = batches_from_pool(pool, args.steps, 16, SEED) if pilot else None
    batch = None if pilot else collate(train[:16]).to(args.device)
    seen = set()
    updates, milestones = [], []
    failure = None
    print(f"start {name} ({args.steps} updates)", flush=True)
    for step in range(1, args.steps + 1):
        ids = next(indices) if pilot else list(range(16))
        if pilot:
            batch = collate([train[i] for i in ids]).to(args.device)
        seen.update(ids)
        prob = teacher_probability(step, warmup)
        diag = {}
        slack = rng.randint(2, 6)
        try:
            loss, preclip = train_update(model, batch, opt, scheduler, slack,
                                         teacher_prob=prob, teacher_rng=tf_rng,
                                         clip_history=history, diagnostics=diag)
        except RuntimeError as err:
            if "non-finite" not in str(err).lower():
                raise
            failure = dict(step=step, reason=str(err))
            break
        updates.append(dict(step=step, loss=loss, preclip=preclip, tf_probability=prob,
                            slack=slack, **diag))
        if not pilot and step in {25, 50, 100, 150, args.steps}:
            milestones.append(dict(step=step, **validation(model, [batch], args.device)))
    norms = np.array([u["preclip"] for u in updates])
    summary = dict(case=name, pool_size=pool, distinct_graphs_seen=len(seen), steps=len(updates),
                   total_graph_draws=16 * (len(updates) + int(failure is not None)),
                   failure_step=failure["step"] if failure else None,
                   preclip_peak=float(norms.max()) if updates else None,
                   peak_step=int(norms.argmax() + 1) if updates else None,
                   preclip_p95=float(np.quantile(norms, .95)) if updates else None,
                   clipped_steps=sum(u["preclip"] > u["clip_limit"] for u in updates),
                   first25_loss=float(np.mean([u["loss"] for u in updates[:25]])) if updates else None,
                   last25_loss=float(np.mean([u["loss"] for u in updates[-25:]])) if updates else None)
    g1 = []
    if pilot and not failure:
        graphs, g1 = evaluate(model, DataLoader(val, batch_size=24, collate_fn=collate), args.device)
        if graphs != len(val):
            raise RuntimeError("missing validation graphs")
        summary["val_graphs"] = graphs
        for row in g1:
            if row["axis"] == "overall":
                for key in ("distance_accuracy", "legal_predecessor", "node_rounds"):
                    summary[row["mode"] + "_" + key] = row[key]
    elif milestones and not failure:
        summary.update(milestones[-1])
    report = dict(settings=settings, updates=updates, milestones=milestones, g1=g1,
                  summary=summary, failure=failure)
    write(path, report)
    print(json.dumps(summary), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", choices=["factorial", "pilot"])
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int)
    p.add_argument("--teacher-steps", type=int, default=32)
    args = p.parse_args()
    pilot = args.experiment == "pilot"
    if args.steps is None:
        args.steps = 128 if pilot else 200
    if args.steps < 1 or (pilot and not 0 <= args.teacher_steps <= args.steps):
        p.error("invalid update or teacher-forcing budget")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    train = CachedGraphs(args.cache, "train")
    val = CachedGraphs(args.cache, "val_id") if pilot else None
    if pilot:
        cases = [(a, "detach", 100., False, pool)
                 for pool in (256, 2000, 20000) for a in ("A", "C")]
        if len(train) < 20000:
            raise ValueError("the largest pilot pool requires 20,000 cached training graphs")
    else:
        cases = [(a, feedback, scale, False, 16) for a in ("A", "C")
                 for feedback in ("ste", "detach") for scale in (1., 100.)]
        cases.append(("A", "ste", 1., True, 16))
    rows = [run_case(args.experiment, *case, train, val, args)["summary"] for case in cases]
    target = args.out / args.experiment / "summary.csv"
    with target.with_suffix(".tmp").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    target.with_suffix(".tmp").replace(target)
    if pilot and all(row["failure_step"] is None for row in rows):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True, layout="constrained")
        for arm, ax in zip(("A", "C"), axes):
            series = [r for r in rows if r["case"].startswith(arm + "-")]
            sizes = [r["pool_size"] for r in series]
            for mode, label in (("teacher_forced", "True previous fields"), ("free_run", "Free run")):
                ax.plot(sizes, [100 * r[mode + "_distance_accuracy"] for r in series],
                        marker="o", label=label)
            ax.set_xscale("log")
            ax.set_xticks(sizes, ["256", "2,000", "20,000"])
            ax.set_title(arm)
            ax.set_xlabel("Available training graphs")
            ax.grid(axis="y", alpha=.25)
        axes[0].set_ylabel("Exact distance on val_id (%)")
        axes[-1].legend()
        fig.suptitle(f"{args.steps} updates per run, 16 graphs per update")
        fig.savefig(target.with_name("val-learning-curve.png"), dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
