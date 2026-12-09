"""Matched local A/C distance-head experiment and paired base-translation diagnostic."""

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random

import torch
from torch.utils.data import DataLoader

from stage1_data import CachedGraphs, DEFAULT_CACHE, collate
from stage1_eval import rate, with_fields
from stage1_g1 import evaluate
from stage1_local_comparison import batches_from_pool
from stage1_model import LoopModel, ModelConfig, distance_decision
from stage1_offset_probe import at_base
from stage1_smoke import write
from stage1_train import optimizer_for, save_checkpoint, teacher_probability, train_update


PLAN = Path(__file__).resolve().parent
DEFAULT_OUT = PLAN / "stage1-smoke" / "head-comparison"
DEFAULT_WEIGHTS = PLAN.parent / "tmp" / "plan014-head-comparison"
POOL, BATCH, STEPS, TF_STEPS, SEED = 2000, 16, 128, 32, 42


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_one(arm, kind, train, args):
    name = f"{arm}-{kind}"
    path = args.weights / f"{name}.pt"
    config = ModelConfig(arm=arm, distance_head_type=kind, feedback_grad="detach",
                         num_distance_classes=128, classification_channel="scalar",
                         readout_scale=100. if kind == "regression" else 1.,
                         layers_per_round=2, dist_enc="scalar_fourier")
    settings = dict(config=asdict(config), seed=SEED, pool=POOL, batch=BATCH, steps=STEPS,
                    tf_steps=TF_STEPS, lr=.001, train_sha256=train.meta["payload_sha256"],
                    device=args.device, torch_version=str(torch.__version__),
                    sources={f: sha(PLAN / f) for f in ("stage1_model.py", "stage1_train.py",
                                                         "stage1_local_comparison.py", "stage1_data.py",
                                                         "stage1_head_comparison.py")})
    if path.exists():
        old = torch.load(path, map_location="cpu", weights_only=True)
        if old["protocol"] != settings:
            raise ValueError(f"incompatible existing run at {path}; use a fresh weights directory")
        log = old["train_log"]
    else:
        torch.manual_seed(SEED)
        model = LoopModel(config).to(args.device)
        optimizer, scheduler = optimizer_for(model, settings["lr"], STEPS)
        slack_rng, teacher_rng = random.Random(SEED), random.Random(SEED + 1)
        sequence = hashlib.sha256()
        seen, updates = set(), []
        for step, ids in enumerate(batches_from_pool(POOL, STEPS, BATCH, SEED), 1):
            seen.update(ids)
            sequence.update(json.dumps(ids).encode())
            batch = collate([train[i] for i in ids]).to(args.device)
            slack = slack_rng.randint(2, 6)
            diag = {}
            loss, norm = train_update(model, batch, optimizer, scheduler, slack,
                                      teacher_prob=teacher_probability(step, TF_STEPS),
                                      teacher_rng=teacher_rng, diagnostics=diag)
            updates.append(dict(step=step, loss=loss, preclip=norm, slack=slack, **diag))
        log = dict(updates=updates, distinct_graphs_seen=len(seen), graph_draws=STEPS * BATCH,
                   sequence_sha256=sequence.hexdigest(), parameters=sum(p.numel() for p in model.parameters()))
        save_checkpoint(path, dict(config=asdict(config), model=model.state_dict(),
                                   protocol=settings, train_log=log))
    write(args.out / f"{name}-train.json", dict(protocol=settings, **log, checkpoint_sha256=sha(path)))
    print(name, "trained", log["distinct_graphs_seen"], flush=True)


def translation(model, batches, device, anchors=None):
    """Rebase the very same graphs to two fixed bases in the cache's numerical regime."""
    if anchors is None:
        from stage1_g1 import WIDE_BASE_BINS, base_bins_for
        anchors = (0, 100 if base_bins_for(batches) == WIDE_BASE_BINS else 60)
    low, high = anchors
    pairs = ((at_base(batch, low), at_base(batch, high)) for batch in batches)
    return paired_translation(model, pairs, device, anchors=anchors)


@torch.inference_mode()
def paired_translation(model, pairs, device, anchors=None):
    modes = ("teacher_forced", "free_run")
    directions = ("all",) if anchors is not None else ("all", "positive", "negative", "zero")
    totals = {(mode, direction): torch.zeros(10, dtype=torch.float64, device=device)
              for mode in modes for direction in directions}
    model.eval()
    for first_batch, last_batch in pairs:
        for name in ("seeds", "depth", "reached", "parents"):
            if not torch.equal(getattr(first_batch, name), getattr(last_batch, name)):
                raise ValueError(f"unpaired graph batches: {name} differs")
        for name in ("valid", "source", "weights", "neighbors", "edge_mask"):
            if not torch.equal(getattr(first_batch.inputs, name), getattr(last_batch.inputs, name)):
                raise ValueError(f"unpaired graph inputs: {name} differs")
        low, high = first_batch.to(device), last_batch.to(device)
        expected = (high.inputs.base - low.inputs.base)[:, None]
        differences = high.distance - low.distance
        if torch.any(low.reached & (differences != expected)):
            raise ValueError("paired reachable target changes do not match the source-base offset")
        signs = dict(all=True, positive=expected > 0, negative=expected < 0, zero=expected == 0)
        for mode in modes:
            states = [model.initial_state(b.inputs) for b in (low, high)]
            for t in range(1, int(low.depth.max()) + 1):
                outputs = []
                for j, b in enumerate((low, high)):
                    state = states[j]
                    if mode == "teacher_forced":
                        state = with_fields(state, b.target(t - 1), model)
                    out = model.step(b.inputs, state)
                    states[j] = out.state
                    outputs.append(out)
                valid = (low.depth >= t)[:, None] & low.inputs.valid & ~low.inputs.source & low.target(t)[1]
                first, last = outputs
                decision = distance_decision(last) - distance_decision(first)
                continuous = last.distance - first.distance
                residual = decision - expected
                for direction in directions:
                    mask = valid & signs[direction]
                    dec = decision[mask].double()
                    cont = continuous[mask].double()
                    err = residual[mask].double()
                    delta = expected.expand_as(valid)[mask].double()
                    totals[mode, direction] += torch.stack((mask.sum(), delta.sum(), dec.sum(), err.abs().sum(),
                                                           cont.sum(), (cont - delta).abs().sum(), (err == 0).sum(),
                                                           (err.abs() <= 1).sum(), (err.abs() <= 2).sum(),
                                                           (err.abs() <= 5).sum()))
    rows = []
    for (mode, direction), values in totals.items():
        n, truth, dec, err, cont, cont_err, exact, close1, close2, close5 = values.tolist()
        if direction == "all" and not n:
            raise ValueError("empty paired validation denominator")
        rows.append(dict(mode=mode, direction=direction, node_rounds=int(n),
                         true_delta=anchors[1]-anchors[0] if anchors is not None else None,
                         mean_true_delta=rate(truth,n), mean_decision_delta=rate(dec,n),
                         mean_abs_decision_residual=rate(err,n), mean_continuous_delta=rate(cont,n),
                         mean_abs_continuous_residual=rate(cont_err,n), exact_translation=rate(exact,n),
                         within_1_fraction=rate(close1,n), within_2_fraction=rate(close2,n),
                         within_5_fraction=rate(close5,n)))
    return rows


def score(path, val, args):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = ModelConfig.from_checkpoint(saved["config"])
    model = LoopModel(config).to(args.device)
    model.load_state_dict(saved["model"])
    batches = DataLoader(val, batch_size=24, collate_fn=collate)
    graphs, rows = evaluate(model, batches, args.device)
    paired = translation(model, batches, args.device)
    if graphs != len(val):
        raise ValueError("incomplete validation set")
    for row in paired:
        overall = next(r for r in rows if r["mode"] == row["mode"] and r["axis"] == "overall")
        if row["node_rounds"] != overall["node_rounds"]:
            raise ValueError("paired and native G1 denominators differ")
    name = f"{config.arm}-{config.distance_head_type}"
    report = dict(case=name, config=asdict(config), checkpoint_sha256=sha(path), graphs=graphs,
                  val_sha256=val.meta["payload_sha256"], rows=rows, translation=paired)
    write(args.out / f"{name}-val.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train", "score", "all"))
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--checkpoint", type=Path, help="score one external checkpoint in a dedicated --out")
    args = p.parse_args()
    if args.checkpoint and (args.action != "score" or args.out.resolve() == DEFAULT_OUT.resolve()):
        p.error("use score with a dedicated --out for an external checkpoint")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cells = [(a, k) for a in ("A", "C") for k in ("regression", "classification")]
    if args.action in ("all", "train"):
        train = CachedGraphs(args.cache, "train")
        if len(train) < POOL:
            p.error("training cache is smaller than the comparison pool")
        args.weights.mkdir(parents=True, exist_ok=True)
        for arm, kind in cells:
            train_one(arm, kind, train, args)
    if args.action in ("all", "score"):
        val = CachedGraphs(args.cache, "val_id")
        paths = [args.checkpoint] if args.checkpoint else [args.weights / f"{a}-{k}.pt" for a, k in cells]
        reports = [score(path, val, args) for path in paths]
        for field in ("rows", "translation"):
            rows = [dict(case=rep["case"], **row) for rep in reports for row in rep[field]]
            output = args.out / ("val_id.csv" if field == "rows" else "paired-b.csv")
            with output.with_suffix(".tmp").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
                writer.writeheader()
                writer.writerows(rows)
            output.with_suffix(".tmp").replace(output)


if __name__ == "__main__":
    main()
