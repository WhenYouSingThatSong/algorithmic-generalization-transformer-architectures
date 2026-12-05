"""Train and evaluate graph-local loops; see README.md for command examples."""
import argparse
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from graph_tasks.coloring import Coloring
from graph_tasks.config import Config, read_config
from graph_tasks.evaluate import SPLIT_SEEDS, evaluate, generator, local_color_probe
from graph_tasks.intervention import Intervention
from graph_tasks.model import GraphLoop

PRESETS = Path(__file__).resolve().with_name("configs")


def train(cfg, channel, regime, device):
    if regime == "self_correction" and cfg.rounds < 2:
        raise ValueError("Self-correction training requires at least two rounds.")
    torch.manual_seed(cfg.seed)
    graph_rng = generator(device, cfg.seed)
    swap_rng = generator(device, cfg.seed + 1)
    model = GraphLoop(cfg.task, cfg.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    events = Counter()
    max_grad_norm = 0.0
    for step in range(cfg.steps):
        instance = cfg.task.sample(cfg.size, cfg.rounds, cfg.batch_size, graph_rng)
        event = (Intervention(cfg.task, instance, cfg.rounds, cfg.swap_probability, swap_rng, cfg.swap_after_round)
                 if regime == "self_correction" else None)
        optimizer.zero_grad(set_to_none=True)
        logits = model(instance.graph, cfg.rounds, channel, event)
        loss = cfg.task.loss(logits, instance)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step + 1}")
        loss.backward()
        norms = [torch.linalg.vector_norm(p.grad.detach()) for p in model.parameters() if p.grad is not None]
        grad_norm = torch.linalg.vector_norm(torch.stack(norms)).item()
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"Nonfinite gradient norm at step {step + 1}")
        max_grad_norm = max(max_grad_norm, grad_norm)
        optimizer.step()
        if event is not None:
            events.update(requested=event.swap.requested.sum().item(), applied=event.swap.applied.sum().item())
    runtime = {"torch_version": str(torch.__version__), "device": str(next(model.parameters()).device),
               "cpu_threads": torch.get_num_threads(),
               "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
    return model, {"steps": cfg.steps, "last_batch_loss": loss.item(), "last_grad_norm": grad_norm,
                   "max_grad_norm": max_grad_norm, "interventions": dict(events), "runtime": runtime}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    cfg_choice = fit.add_mutually_exclusive_group(required=True)
    cfg_choice.add_argument("--task", choices=("path", "coloring"))
    cfg_choice.add_argument("--config", type=Path)
    fit.add_argument("--channel", choices=("discrete", "continuous"), default="continuous")
    fit.add_argument("--training", choices=("normal", "self_correction"), default="normal")
    fit.add_argument("--steps", type=int)
    fit.add_argument("--seed", type=int)
    fit.add_argument("--output", type=Path, help="New directory for the checkpoint and ID metrics.")
    test = commands.add_parser("eval")
    test.add_argument("checkpoint", type=Path)
    test.add_argument("--split", choices=SPLIT_SEEDS, default="dev")
    test.add_argument("--batches", type=int)
    test.add_argument("--probe", choices=("clean", "swap", "local-color"), default="clean")
    test.add_argument("--edge-probability", type=float, help="Change graph-coloring test density.")
    test.add_argument("--clue-fraction", type=float, help="Change the fraction of fixed coloring clues at evaluation.")
    for p in (fit, test):
        p.add_argument("--size", type=int, help="Grid side (path) or vertex count (coloring).")
        p.add_argument("--rounds", type=int)
        p.add_argument("--batch-size", type=int)
        p.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.command == "train":
        cfg = read_config(args.config or PRESETS / (args.task + ".yaml"))
        overrides = {k: getattr(args, k) for k in ("size", "rounds", "batch_size", "steps", "seed")
                     if getattr(args, k) is not None}
        cfg = replace(cfg, **overrides)
        cfg.validate()
        if args.output is not None and args.output.exists():
            parser.error(f"Output directory already exists: {args.output}")
        model, training = train(cfg, args.channel, args.training, args.device)
        evaluation = evaluate(model, cfg, args.channel, cfg.size, cfg.rounds, cfg.eval_batches, "id", args.device)
        report = {"task": cfg.task.kind, "channel": args.channel, "training": args.training,
                  "train": training, "evaluation": evaluation}
        if args.output is not None:
            args.output.mkdir(parents=True)
            torch.save({"config": cfg.as_dict(), "channel": args.channel, "training": args.training,
                        "model": model.state_dict()}, args.output / "model.pt")
            (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    else:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        cfg = Config.from_dict(state["config"])
        if args.batch_size is not None:
            if args.batch_size < 1:
                parser.error("--batch-size must be positive.")
            cfg = replace(cfg, batch_size=args.batch_size)
        coloring_overrides = {k: getattr(args, k) for k in ("edge_probability", "clue_fraction")
                              if getattr(args, k) is not None}
        if coloring_overrides:
            if not isinstance(cfg.task, Coloring):
                parser.error("--edge-probability and --clue-fraction apply only to coloring.")
            cfg = replace(cfg, task=replace(cfg.task, **coloring_overrides))
        size = cfg.size if args.size is None else args.size
        rounds = cfg.rounds if args.rounds is None else args.rounds
        batches = cfg.eval_batches if args.batches is None else args.batches
        cfg.task.validate(size)
        model = GraphLoop(cfg.task, cfg.model).to(args.device)
        model.load_state_dict(state["model"])
        inputs = (model, cfg, state["channel"], size, rounds, batches, args.split, args.device)
        evaluation = (local_color_probe(*inputs) if args.probe == "local-color"
                      else evaluate(*inputs, swapped=args.probe == "swap"))
        report = {"task": cfg.task.kind, "channel": state["channel"], "training": state["training"],
                  "evaluation": evaluation}
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
