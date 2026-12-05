"""Train a clean baseline or evaluate a checkpoint on new sequence lengths."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from beyond_tasks import PRESETS, make_world
from beyond_tasks.model import BeyondLoop, ModelConfig
from beyond_tasks.tasks import World


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


@torch.no_grad()
def score(model, world, length, budgets, batches, batch_size, rng, device):
    """Every budget is evaluated on exactly the same queries."""
    model.eval()
    correct = [0] * len(budgets)
    lengths = torch.full((batch_size,), length, dtype=torch.long)
    device_lengths = lengths.to(device)
    for _ in range(batches):
        batch = world.sample(lengths, rng)
        tokens, answers = batch.tokens.to(device), batch.answers.to(device)
        for i, rounds in enumerate(budgets):
            logits = model(tokens, device_lengths, rounds)
            correct[i] += int((logits.argmax(-1) == answers).sum())
    total = batches * batch_size
    return [{"length": length, "hops": length - 1, "rounds": length if r is None else r,
             "correct": hits, "examples": total, "accuracy": hits / total}
            for r, hits in zip(budgets, correct)]


def train(args):
    if not 2 <= args.start_length <= args.max_length:
        raise ValueError("Require 2 <= start-length <= max-length")
    if not math.isfinite(args.lr) or args.lr <= 0 or not 0 < args.threshold <= 1:
        raise ValueError("Expected a positive learning rate and a threshold in (0, 1].")
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    torch.manual_seed(args.seed)
    data = torch.Generator().manual_seed(args.seed)
    schedule = torch.Generator().manual_seed(args.seed + 1)
    validation = torch.Generator().manual_seed(args.seed + 2)
    world = make_world(args.task, args.world_seed)
    cfg = ModelConfig(args.mode, args.width, args.heads, args.layers)
    model = BeyondLoop(world.symbols, cfg).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    cap = args.start_length
    longest_seen = 0
    for step in range(1, args.steps + 1):
        model.train()
        lengths = torch.randint(2, cap + 1, (args.batch_size,), generator=data)
        longest_seen = max(longest_seen, int(lengths.max()))
        batch = world.sample(lengths, data)
        rounds = None
        if cfg.mode == "dr":
            rounds = int(torch.poisson(torch.tensor(4.0), generator=schedule).clamp(2, 8))
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch.tokens.to(args.device), lengths.to(args.device), rounds)
        loss = F.cross_entropy(logits, batch.answers.to(args.device))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        loss.backward()
        optimizer.step()
        if cap < args.max_length and step < args.steps:
            if cfg.mode == "mr" and step % args.curriculum_every == 0:
                cap += 1
            elif cfg.mode == "dr" and step % args.check_every == 0:
                gate = score(model, world, cap, [8], args.check_batches, args.batch_size, validation, args.device)
                if gate[0]["accuracy"] >= args.threshold:
                    cap += 1

    settings = {k: v for k, v in vars(args).items() if k not in ("command", "output")}
    summary = {"last_loss": loss.item(), "curriculum_cap": cap, "max_length_seen": longest_seen}
    checkpoint = {"task": args.task, "world": asdict(world), "config": asdict(cfg),
                  "model": model.state_dict(), "settings": settings, "summary": summary}
    args.output.mkdir(parents=True, exist_ok=False)
    partial = args.output / "model.pt.partial"
    torch.save(checkpoint, partial)
    partial.replace(args.output / "model.pt")
    return {"checkpoint": str(args.output / "model.pt"), **summary}


def evaluate(args):
    if min(args.lengths) < 2:
        raise ValueError("Real input length includes the initial state and at least one operation.")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = ModelConfig(**saved["config"])
    world = World(**saved["world"])
    model = BeyondLoop(world.symbols, cfg).to(args.device)
    model.load_state_dict(saved["model"])
    budgets = args.rounds or ([None] if cfg.mode == "mr" else [8])
    results = []
    base_seed = {"dev": 31000019, "test": 41000029}[args.split]
    for length in args.lengths:
        rng = torch.Generator().manual_seed(base_seed + length)
        results.extend(score(model, world, length, budgets, args.batches, args.batch_size, rng, args.device))
    return {"task": saved["task"], "model": cfg.mode, "world_seed": saved["settings"]["world_seed"],
            "train_max_length_seen": saved["summary"]["max_length_seen"], "split": args.split,
            "split_seed": base_seed, "batch_size": args.batch_size, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List all 22 paper presets")
    fit = commands.add_parser("train")
    fit.add_argument("--task", required=True, choices=PRESETS)
    fit.add_argument("--mode", choices=("mr", "dr"), default="mr")
    fit.add_argument("--output", type=Path, required=True, help="New checkpoint directory")
    fit.add_argument("--width", type=positive, default=256)
    fit.add_argument("--heads", type=positive, default=2)
    fit.add_argument("--layers", type=positive, default=3)
    fit.add_argument("--steps", type=positive, default=12000)
    fit.add_argument("--lr", type=float, default=3e-4)
    fit.add_argument("--seed", type=int, default=17)
    fit.add_argument("--world-seed", type=int, default=42)
    fit.add_argument("--start-length", type=positive, default=3)
    fit.add_argument("--max-length", type=positive, default=12)
    fit.add_argument("--curriculum-every", type=positive, default=1000, help="MR steps per length increment")
    fit.add_argument("--check-every", type=positive, default=100, help="DR steps between curriculum checks")
    fit.add_argument("--check-batches", type=positive, default=4)
    fit.add_argument("--threshold", type=float, default=0.95)
    test = commands.add_parser("eval")
    test.add_argument("checkpoint", type=Path)
    test.add_argument("--lengths", nargs="+", type=positive, required=True)
    test.add_argument("--rounds", nargs="+", type=positive, help="Fixed budgets. Defaults: MR=n, DR=8.")
    test.add_argument("--batches", type=positive, default=8)
    test.add_argument("--split", choices=("dev", "test"), default="dev")
    for cmd in (fit, test):
        cmd.add_argument("--batch-size", type=positive, default=32)
        cmd.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.command == "list":
        print("\n".join(PRESETS))
    else:
        report = train(args) if args.command == "train" else evaluate(args)
        print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
