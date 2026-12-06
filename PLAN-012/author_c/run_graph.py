"""Train/evaluate clean graph Loops on CLRS Bellman-Ford or RUN-CSP 3-COL."""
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
from author_c.graph_models import color_step, ford_step, make_model
from author_c.prepare import ARCHIVES, HERE, blob_id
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
def evaluate(model, task, data, rounds, batch_size, device):
    rng = torch.Generator().manual_seed(81021)
    model.eval()
    hits = total = 0
    graph_hits = 0
    for start in range(0, len(data), batch_size):
        indices = list(range(start, min(len(data), start + batch_size)))
        _, match = execute(model, task, data.batch(indices, device), rounds, rng)
        hits += int(match.sum())
        total += match.numel()
        graph_hits += int(match.reshape(len(indices), -1).all(1).sum())
    result = {"graphs": len(data), "whole_graph_correct": graph_hits,
              "whole_graph_accuracy": graph_hits / len(data)}
    if task == "bellman-ford":
        result.update(pointer_correct=hits, nodes=total, pointer_accuracy=hits / total)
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
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--width", type=positive)
    train.add_argument("--heads", type=positive)
    train.add_argument("--layers", type=positive)
    train.add_argument("--steps", type=positive)
    train.add_argument("--seed", type=int, default=17)
    train.add_argument("--lr", type=float)
    test = commands.add_parser("eval")
    test.add_argument("checkpoint", type=Path)
    test.add_argument("--split", choices=("val", "test"), default="val")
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
        metrics = evaluate(model, task, data, rounds, args.batch_size, args.device)
        print(json.dumps(dict(task=task, split=args.split, rounds=rounds, training="normal",
                              perturbation="none", **metrics)))
        return
    for name, value in TRAIN_DEFAULTS[args.task].items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    if args.steps is None:
        parser.error("--steps is required for 3color")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Expected a finite positive learning rate.")
    if args.output.exists():
        parser.error(f"Choose a new run directory: {args.output}")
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
    args.output.mkdir(parents=True, exist_ok=False)
    for step in range(1, args.steps + 1):
        indices = torch.randint(len(data), (args.batch_size,), generator=draw).tolist()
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
    settings = dict(task=args.task, config=asdict(cfg), rounds=rounds, steps=args.steps, seed=args.seed,
                    batch_size=args.batch_size, lr=args.lr, training="normal",
                    source="CLRS-30" if args.task == "bellman-ford" else COLOR_SPLITS["train"],
                    optimizer=type(opt).__name__, weight_decay=opt.param_groups[0]["weight_decay"],
                    grad_clip_norm=1.0 if ford else None, lr_schedule="constant",
                    training_graphs=len(data), last_loss=loss.item(), last_grad_norm=norm.item())
    target = args.output / "model.pt"
    partial = target.with_suffix(".pt.partial")
    torch.save(dict(model=model.state_dict(), **settings), partial)
    partial.replace(target)
    print(json.dumps(dict(checkpoint=str(target), **settings), allow_nan=False))


if __name__ == "__main__":
    main()
