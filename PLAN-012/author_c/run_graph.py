"""Train graph Loops and evaluate clean CLRS Bellman-Ford or RUN-CSP 3-COL."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from author_c.graph_data import BellmanFord, ThreeColor
from author_c.ford_exchange import FordExchange
from author_c.graph_models import color_step, ford_step, make_model
from author_c.prepare import ARCHIVES, HERE, blob_id
from author_c.training import ExchangeLog, recorded_run, write_weights
from graph_tasks.model import ModelConfig


COLOR_SPLITS = {"train": "3COL_100_Train", "val": "3COL_100_Eval", "test": "3COL_150_Eval"}

# Bellman–Ford follows Mind the Gap, Appendix A, Table 8 (node Loop adaptation).
TRAIN_DEFAULTS = {
    "bellman-ford": dict(width=128, heads=1, layers=1, steps=10000, batch_size=32, lr=1e-4, rounds=16),
    "3color": dict(width=64, heads=4, layers=1, batch_size=16, lr=1e-3, rounds=25),
}


def dataset(task, split, directory):
    if task == "bellman-ford":
        return BellmanFord(directory or HERE / "clrs30", split)
    name = COLOR_SPLITS[split]
    archive = (directory or HERE / "data") / (name + ".tar.bz2")
    if not archive.is_file() or blob_id(archive) != ARCHIVES[name]:
        raise ValueError(f"Expected original {archive}. Run author_c/prepare.py coloring first.")
    return ThreeColor(archive)


def execute(model, task, batch, rounds, rng):
    if task == "bellman-ford":
        return ford_step(model, batch, rounds)
    weights = batch["weights"]
    priority = torch.rand(weights.shape[:2], generator=rng).to(weights.device)
    return color_step(model, batch, rounds, priority)


@torch.no_grad()
def evaluate(model, task, data, rounds, batch_size, device, *, paired_swap=False):
    rng = torch.Generator().manual_seed(81021)
    if paired_swap and (task != "bellman-ford" or rounds < 2 or batch_size < 2):
        raise ValueError("Paired swaps require Bellman-Ford, at least two rounds and batch_size >= 2.")
    effect = dict(examples=0, requested=0, available=0, applied=0, target_correct_to_wrong=0,
                  target_wrong_to_correct=0, clean_target_correct=0, swapped_target_correct=0)
    model.eval()
    hits = total = 0
    graph_hits = 0
    loss_sum = 0.
    for start in range(0, len(data), batch_size):
        indices = list(range(start, min(len(data), start + batch_size)))
        loss, match = execute(model, task, data.batch(indices, device), rounds, rng)
        if task == "bellman-ford":
            loss_sum += loss.item() * len(indices)
        if paired_swap:
            effect["examples"] += len(indices)
            if len(indices) >= 2:
                cpu_batch = data.batch(indices, "cpu")
                event = FordExchange.plan(cpu_batch, rounds, 1., rng)
                _, changed = ford_step(model, {k: v.to(device) for k, v in cpu_batch.items()}, rounds, event)
                r, s = event.rows.to(device), event.slots.to(device)
                before, after = match[r, s], changed[r, s]
                for key in ("requested", "available", "applied"):
                    effect[key] += event.counts[key]
                effect["clean_target_correct"] += int(before.sum())
                effect["swapped_target_correct"] += int(after.sum())
                effect["target_correct_to_wrong"] += int((before & ~after).sum())
                effect["target_wrong_to_correct"] += int((~before & after).sum())
        hits += int(match.sum())
        total += match.numel()
        graph_hits += int(match.reshape(len(indices), -1).all(1).sum())
    result = {"graphs": len(data), "whole_graph_correct": graph_hits,
              "whole_graph_accuracy": graph_hits / len(data)}
    if task == "bellman-ford":
        result.update(pointer_correct=hits, nodes=total, pointer_accuracy=hits / total,
                      graph_weighted_batch_loss=loss_sum / len(data))
    if paired_swap:
        result["paired_swap"] = dict(seed=81021, probability=1., batch_size=batch_size, **effect)
    return result


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--task", required=True, choices=("bellman-ford", "3color"))
    train.add_argument("--training", choices=("normal", "self_correction"), default="normal")
    train.add_argument("--swap-probability", type=float, default=.5)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--width", type=positive)
    train.add_argument("--heads", type=positive)
    train.add_argument("--layers", type=positive)
    train.add_argument("--steps", type=positive)
    train.add_argument("--seed", type=int, default=17)
    train.add_argument("--lr", type=float)
    train.add_argument("--record-every", type=positive, default=1000, help="Bellman-Ford validation/snapshot interval")
    resume = commands.add_parser("resume", help="Continue a Bellman-Ford run from its latest complete snapshot")
    resume.add_argument("output", type=Path)
    resume.add_argument("--device", help="Defaults to the device recorded when the run started")
    test = commands.add_parser("eval")
    test.add_argument("checkpoint", type=Path)
    test.add_argument("--split", choices=("val", "test"), default="val")
    test.add_argument("--paired-swap", action="store_true", help="Also compare clean vs swapped final target pointers")
    for p in (train, test):
        p.add_argument("--data-dir", type=Path)
        p.add_argument("--rounds", type=positive)
        p.add_argument("--batch-size", type=positive, default=None if p is train else 16)
        p.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.command == "eval":
        ckpt = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        task = ckpt["task"]
        model = make_model(task, ModelConfig(**ckpt["config"])).to(args.device)
        model.load_state_dict(ckpt["model"])
        rounds = args.rounds or ckpt["rounds"]
        data = dataset(task, args.split, args.data_dir)
        metrics = evaluate(model, task, data, rounds, args.batch_size, args.device, paired_swap=args.paired_swap)
        print(json.dumps(dict(task=task, split=args.split, rounds=rounds, training=ckpt.get("training", "normal"),
                              perturbation="paired_oracle_swap" if args.paired_swap else "none", **metrics)))
        return
    if args.command == "train":
        for name, value in TRAIN_DEFAULTS[args.task].items():
            if getattr(args, name) is None:
                setattr(args, name, value)
        if args.steps is None:
            parser.error("--steps is required for 3color")
        if not math.isfinite(args.lr) or args.lr <= 0:
            parser.error("Expected a finite positive learning rate.")
        if args.training == "self_correction" and (args.task != "bellman-ford" or args.rounds < 2
                or args.batch_size < 2 or not 0 <= args.swap_probability <= 1):
            parser.error("Graph D needs Bellman-Ford, two rounds, batch >= 2 and swap probability in [0,1].")
    if args.command == "resume" or args.task == "bellman-ford":
        with recorded_run(args, "bellman-ford") as (args, run):
            if run.step == args.steps:
                print(json.dumps(dict(checkpoint=str(args.output / "model.pt"), steps=run.step)))
            else:
                train_loop(args, run)
    else:
        train_loop(args)


def train_loop(args, run=None):
    torch.manual_seed(args.seed)
    draw = torch.Generator().manual_seed(args.seed)
    priority = torch.Generator().manual_seed(args.seed + 1)
    cfg = ModelConfig(width=args.width, heads=args.heads, layers=args.layers)
    cfg.validate()
    model = make_model(args.task, cfg).to(args.device)
    ford = args.task == "bellman-ford"
    opt = (torch.optim.Adam if ford else torch.optim.AdamW)(model.parameters(), lr=args.lr)
    data = dataset(args.task, "train", args.data_dir)
    rounds = args.rounds
    regime = getattr(args, "training", "normal")  # C manifests written before D had no training argument.
    dirty = regime == "self_correction"
    settings = dict(task=args.task, config=asdict(cfg), rounds=rounds, seed=args.seed,
                    batch_size=args.batch_size, lr=args.lr, training=regime,
                    source="CLRS-30" if ford else COLOR_SPLITS["train"],
                    optimizer=type(opt).__name__, weight_decay=opt.param_groups[0]["weight_decay"],
                    grad_clip_norm=1.0 if ford else None, lr_schedule="constant", training_graphs=len(data))
    generators = dict(draw=draw, priority=priority)
    if dirty:
        noise = torch.Generator().manual_seed(args.seed + 3)
        generators["noise"] = noise
        dose = ExchangeLog(run.saved)
        settings.update(swap_probability=args.swap_probability, donor_rule="oracle_reach_or_finite_distance")
    if run:
        val = dataset(args.task, "val", args.data_dir)
        directory = args.data_dir or HERE / "clrs30"
        settings["data_blobs"] = {s: blob_id(directory / f"{s}.npz") for s in ("train", "val")}
        if run.saved and settings["data_blobs"] != run.saved["data_blobs"]:
            raise ValueError("The CLRS training or validation split changed since this snapshot.")
        run.restore(model, opt, None, generators)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    for step in range((run.step if run else 0) + 1, args.steps + 1):
        indices = torch.randint(len(data), (args.batch_size,), generator=draw).tolist()
        if dirty:
            cpu_batch = data.batch(indices, "cpu")
            event = FordExchange.plan(cpu_batch, rounds, args.swap_probability, noise)
            batch = {k: v.to(args.device) for k, v in cpu_batch.items()}
            loss, _ = ford_step(model, batch, rounds, event)
            dose.add(step, event.after_round, event.counts)
        else:
            loss, _ = execute(model, args.task, data.batch(indices, args.device), rounds, priority)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if ford:
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        else:
            norm = torch.stack([p.grad.detach().norm() for p in model.parameters() if p.grad is not None]).norm()
        if not torch.isfinite(loss) or not torch.isfinite(norm):
            raise FloatingPointError(f"Nonfinite loss or gradient at step {step}")
        opt.step()
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.5f}", file=sys.stderr, flush=True)
            if dirty:
                print(json.dumps(dict(step=step, last_100=dict(dose.windows[step - 99]))), file=sys.stderr, flush=True)
        if run:
            run.observe(loss.item(), norm.item(), args.lr)
            if run.due(step):
                payload = dict(model=model.state_dict(), **settings, steps=step,
                               last_loss=loss.item(), last_grad_norm=norm.item())
                if dirty:
                    payload.update(dose.report())
                run.record(step, payload, model, opt, None, generators,
                           lambda: dict(split="val", rounds=rounds, batch_size=16,
                                        **evaluate(model, args.task, val, rounds, 16, args.device)),
                           **({"interventions_cumulative": dict(dose.total)} if dirty else {}),
                           last_loss=loss.item(), last_grad_norm=norm.item(), last_update_lr=args.lr)
    settings.update(steps=args.steps, last_loss=loss.item(), last_grad_norm=norm.item())
    if dirty:
        settings["interventions"] = dict(dose.total)
    target = args.output / "model.pt"
    if not run:
        write_weights(target, dict(model=model.state_dict(), **settings))
    print(json.dumps(dict(checkpoint=str(target), **settings), allow_nan=False))


if __name__ == "__main__":
    main()
