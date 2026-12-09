"""Reproduce the seven stage-1 gates without launching a full training run."""

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
from unittest.mock import patch

import torch

from stage1_data import CachedGraphs, DEFAULT_CACHE, collate, make_example, SEED_START
from stage1_model import ModelConfig, LoopModel
import stage1_train as train


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


@torch.no_grad()
def norm_check(model, batch):
    model.eval()
    traces = {}
    for arm_h in sorted(set(batch.depth.tolist())):
        traces[str(arm_h)] = {"hidden_mean": [], "hidden_p95": [], "block_mean": []}
    block = []

    def observe(_, args):
        block.append(args[0].detach().norm(dim=-1))

    token = model.distance_head.register_forward_pre_hook(observe)
    try:
        for t, out in enumerate(model.rollout(batch.inputs, 3 * int(batch.depth.max())), 1):
            local = block.pop()
            hidden = out.state[2].norm(dim=-1)
            for h, row in traces.items():
                if t <= 3 * int(h):
                    mask = batch.inputs.valid & (batch.depth == int(h)).unsqueeze(1)
                    row["hidden_mean"].append(float(hidden[mask].mean()))
                    row["hidden_p95"].append(float(torch.quantile(hidden[mask], .95)))
                    row["block_mean"].append(float(local[mask].mean()))
    finally:
        token.remove()
    ratios = []
    for h, row in traces.items():
        for curve in row.values():
            early = max(curve[:int(h)])
            ratios.append(max(curve[int(h):]) / max(early, 1e-12))
    return dict(passed=all(math.isfinite(x) and x <= 2 for x in ratios),
                criterion="max over H+1..3H <= 2x max over 1..H; means and hidden P95, by actual H",
                max_ratio=max(ratios), traces=traces)


def overfit(cache, out, device, width, lr, seed, enc, heads=4, ffn_mult=4):
    # While the larger cache is being materialized the exact same first 16 graphs
    # can be reconstructed by seed; the IDs are logged in either case.
    if (cache / "train.npz").is_file():
        examples = CachedGraphs(cache, "train")[:16]
    else:
        examples = [make_example("train", SEED_START["train"] + i) for i in range(16)]
    if len(examples) != 16:
        raise ValueError("the overfit gate requires exactly 16 graphs")
    batch = collate(examples).to(device)
    log = dict(graph_seeds=batch.seeds.tolist(), depths=batch.depth.tolist(), seed=seed, graphs=16,
               steps=200, lr=lr, device=str(device), torch=torch.__version__, cases={})
    for arm in ("A", "C"):
        for layers in (1, 2):
            torch.manual_seed(seed)
            rng = random.Random(seed)
            config = ModelConfig(arm=arm, dist_enc=enc, layers_per_round=layers,
                                 d_model=width, n_heads=heads, ffn_mult=ffn_mult,
                                 feedback_grad="ste")
            model = LoopModel(config).to(device)
            opt, scheduler = train.optimizer_for(model, lr, 200)
            init = norm_check(model, batch)
            history = []
            peak = 0.
            failure = None
            for update in range(1, 201):
                try:
                    loss, raw_norm = train.train_update(model, batch, opt, scheduler, rng.randint(2, 6))
                except RuntimeError as err:
                    if "non-finite" not in str(err):
                        raise
                    failure = dict(step=update, reason=str(err))
                    print(arm, layers, failure, flush=True)
                    break
                if not math.isfinite(loss):
                    failure = dict(step=update, reason="nonfinite loss")
                    break
                peak = max(peak, raw_norm)
                if update in (1, 25, 50, 100, 150, 200):
                    record = dict(step=update, loss=loss, preclip_norm=raw_norm,
                                  **train.validation(model, [batch], device))
                    print(arm, layers, json.dumps(record), flush=True)
                    history.append(record)
            fitted = norm_check(model, batch)
            scores = history[-1] if history else {"distance_accuracy": 0.0, "legal_pred": 0.0}
            log["cases"][f"{arm}{layers}"] = dict(config=asdict(config), history=history,
                overfit_passed=failure is None and min(scores["distance_accuracy"], scores["legal_pred"]) >= 0.99,
                failure=failure, finite_updates=200 if failure is None else update-1, max_preclip_norm=peak, clip_limit=1.,
                initial_norms=init, fitted_norms=fitted)
            write(out / "overfit.json", log)
            del model, opt, scheduler
    log["overfit_passed"] = all(row["overfit_passed"] for row in log["cases"].values())
    log["norms_passed"] = all(row["initial_norms"]["passed"] and row["fitted_norms"]["passed"]
                              for row in log["cases"].values())
    write(out / "overfit.json", log)
    return log


def selection_check(device):
    # Execute an entire two-epoch fit in an isolated cache with no test split.
    from stage1_data import prepare_split
    opened = []
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        prepare_split(root, "train", 4)
        prepare_split(root, "val_id", 3)

        def guarded(path, split):
            opened.append(split)
            if split not in ("train", "val_id"):
                raise AssertionError(f"training requested {split}")
            return CachedGraphs(path, split)

        with patch.object(train, "CachedGraphs", guarded):
            train.fit(root, root / "fit", ModelConfig(arm="A", d_model=16, n_heads=2),
                      42, 2, 4, .001, device)
        run = root / "fit"
        log = [json.loads(s) for s in (run / "training.jsonl").read_text().splitlines()]
        expected = max(log, key=lambda row: train.ranking(row["val_id"]))["epoch"]
        best = torch.load(run / "best_id.pt", map_location="cpu", weights_only=True)
        last = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
        tie = train.ranking(dict(distance_accuracy=.7, distance_loss=.1)) > train.ranking(
            dict(distance_accuracy=.7, distance_loss=.2))
        return dict(passed=(opened == ["train", "val_id"] and best["epoch"] == expected
                            and last["epoch"] == 2 and tie), splits_opened=opened, expected_best=expected,
                    actual_best=best["epoch"], last_epoch=last["epoch"], distance_loss_breaks_ties=tie,
                    records=log)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--part", choices=("all", "overfit", "checks", "summarize"), default="all")
    p.add_argument("--device", default="cuda")
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--dist-enc", choices=("scalar", "scalar_fourier"), default="scalar_fourier")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(2)
    if args.part in ("overfit", "all"):
        fitted = overfit(args.cache, args.out, args.device, args.width, args.lr, args.seed, args.dist_enc)
        if args.part == "overfit":
            return 0 if fitted["overfit_passed"] and fitted["norms_passed"] else 1
    if args.part in ("checks", "all"):
        from stage1_structural import structural_checks
        from stage1_eval import evaluate, write_reports
        val = CachedGraphs(args.cache, "val_id")
        batch = collate(val[:4]).to(args.device)
        checks = structural_checks(batch, args.device)
        torch.manual_seed(args.seed)
        ev_model = LoopModel(ModelConfig(arm="C", d_model=64, n_heads=4)).to(args.device)
        report = evaluate(ev_model, [batch], args.device)
        write_reports({"val_id": report}, args.out / "eval")
        saved = json.loads((args.out / "eval" / "metrics.json").read_text(encoding="utf-8"))["splits"]["val_id"]
        phases = saved["rollout"]["graph_relative"]
        good = (set(saved) == {"basic", "rollout", "oracle", "natural_errors", "trust_probe"}
                and set(phases) == {"H", "1.5H", "2H", "3H"}
                and {"low", "high", "clean_control", "window_round_counts"} <= set(saved["trust_probe"])
                and saved["basic"]["at_H"]["counts"]["graphs"] == len(batch.depth)
                and (args.out / "eval" / "metrics.csv").stat().st_size > 0)
        checks["evaluation"] = dict(passed=good, sections=list(report), graph_seeds=batch.seeds.tolist(),
                                    split="val_id", checkpoint="random initialization, smoke only")
        checks["selection"] = selection_check(args.device)
        write(args.out / "checks.json", checks)
        if args.part == "checks":
            return 0 if all(value["passed"] for value in checks.values()) else 1
    if args.part in ("summarize", "all"):
        checks = json.loads((args.out / "checks.json").read_text(encoding="utf-8"))
        over = json.loads((args.out / "overfit.json").read_text(encoding="utf-8"))
        gates = {key: value["passed"] for key, value in checks.items()}
        gates.update(overfit=over["overfit_passed"], norms=over["norms_passed"])
        passed = len(gates) == 7 and all(gates.values())
        write(args.out / "gates.json", dict(gates=gates, passed=passed))
        print(json.dumps(gates), flush=True)
        return 0 if passed else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
