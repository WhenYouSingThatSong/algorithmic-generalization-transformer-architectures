"""Train one or all four cells. Evaluate any saved cell on paired clean/swapped graphs."""
import argparse
from collections import Counter
from dataclasses import asdict, replace
from itertools import product
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

# Allow a direct invocation from the repository root or another working directory.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from loop_grid.config import Config, load_config
from loop_grid.corruption import plan_swap
from loop_grid.model import LoopModel
from loop_grid.task import oracle, sample_graph


CHANNELS = ("discrete", "continuous")
REGIMES = ("normal", "self_correction")
DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")


def stream(seed, device):
    return torch.Generator(device=device).manual_seed(seed)


def supervised_loss(logits, targets, graph, cfg):
    supervised = (graph.layer > 0).expand_as(targets)
    if cfg.training.supervision == "resolved":
        supervised = supervised & (targets != cfg.task.empty)
    return F.cross_entropy(logits[supervised], targets[supervised])


def accuracy_counts(predictions, targets, graph):
    final = predictions[-1, :, graph.layer > 0] == targets[-1, :, graph.layer > 0]
    t = torch.arange(1, targets.size(0) + 1, device=targets.device)
    frontier = (graph.layer == t[:, None, None]).expand_as(targets)
    return Counter(final_correct=final.sum().item(), final_slots=final.numel(),
                   frontier_correct=(predictions.eq(targets) & frontier).sum().item(),
                   frontier_slots=frontier.sum().item())


def swap_counts(predictions, targets, swap, teacher_targets=None):
    t = swap.after_round - 1
    before = predictions[t] if teacher_targets is None else teacher_targets[t]
    inserted = swap.replace(before)
    spoiled = (before == targets[t]) & (inserted != targets[t])
    return Counter(requested=swap.requested.sum().item(), applied=swap.applied.sum().item(),
                   changed=(inserted != before).sum().item(), spoiled=spoiled.sum().item(),
                   repaired_next=(spoiled & predictions[t + 1].eq(targets[t + 1])).sum().item(),
                   repaired_final=(spoiled & predictions[-1].eq(targets[-1])).sum().item())


@torch.no_grad()
def evaluate(model, cfg, channel, device):
    model.eval()
    data_rng = stream(cfg.training.seed + 2, device)
    swap_rng = stream(cfg.training.seed + 3, device)
    clean, swapped, events = Counter(), Counter(), Counter()
    for _ in range(cfg.training.eval_batches):
        graph = sample_graph(cfg.task, cfg.training.batch_size, data_rng)
        targets = oracle(graph, cfg.task)
        swap = plan_swap(graph, targets, cfg.corruption, swap_rng)
        clean_ids = model(graph, cfg.task.rounds, channel).argmax(-1)
        swapped_ids = model(graph, cfg.task.rounds, channel, swap).argmax(-1)
        clean.update(accuracy_counts(clean_ids, targets, graph))
        swapped.update(accuracy_counts(swapped_ids, targets, graph))
        events.update(swap_counts(swapped_ids, targets, swap))
    for counts in (clean, swapped):
        for metric in ("final", "frontier"):
            counts[metric + "_accuracy"] = counts[metric + "_correct"] / counts[metric + "_slots"]
    return {"clean": dict(clean), "swapped": dict(swapped), "events": dict(events)}


def train_cell(cfg, channel, regime, device):
    if regime not in REGIMES:
        raise ValueError(f"Unknown training regime: {regime}")
    tr = cfg.training
    torch.manual_seed(tr.seed)
    data_rng = stream(tr.seed, device)
    swap_rng = stream(tr.seed + 1, device)
    model = LoopModel(cfg.task, cfg.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tr.learning_rate)
    train_events = Counter()
    for step in range(tr.steps):
        graph = sample_graph(cfg.task, tr.batch_size, data_rng)
        targets = oracle(graph, cfg.task)
        swap = plan_swap(graph, targets, cfg.corruption, swap_rng) if regime == "self_correction" else None
        teacher = targets if channel == "discrete" and tr.discrete_feedback == "teacher_forced" else None
        optimizer.zero_grad(set_to_none=True)
        logits = model(graph, cfg.task.rounds, channel, swap, teacher)
        loss = supervised_loss(logits, targets, graph, cfg)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step + 1}")
        loss.backward()
        optimizer.step()
        if swap is not None:
            train_events.update(swap_counts(logits.detach().argmax(-1), targets, swap, teacher))
    return model, {"steps": tr.steps, "last_batch_loss": loss.item(), "events": dict(train_events)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    train.add_argument("--channel", choices=(*CHANNELS, "all"), default="all")
    train.add_argument("--training", choices=(*REGIMES, "all"), default="all")
    train.add_argument("--steps", type=int, help="Override training.steps (e.g. 2 for a smoke run).")
    train.add_argument("--output", type=Path, help="Save each cell in a new subdirectory here.")
    evaluate_cmd = commands.add_parser("eval")
    evaluate_cmd.add_argument("checkpoint", type=Path)
    for cmd in (train, evaluate_cmd):
        cmd.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.command == "eval":
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        cfg = Config.from_dict(state["config"])
        model = LoopModel(cfg.task, cfg.model).to(args.device)
        model.load_state_dict(state["model"])
        report = evaluate(model, cfg, state["channel"], args.device)
        print(json.dumps(report, indent=2))
        return

    cfg = load_config(args.config)
    if args.steps is not None:
        cfg = replace(cfg, training=replace(cfg.training, steps=args.steps))
        cfg.validate()
    channels = CHANNELS if args.channel == "all" else (args.channel,)
    regimes = REGIMES if args.training == "all" else (args.training,)
    cells = list(product(channels, regimes))
    if args.output:
        for channel, regime in cells:
            if (args.output / f"{channel}-{regime}").exists():
                parser.error(f"Output cell already exists: {channel}-{regime}")
    for channel, regime in cells:
        model, training = train_cell(cfg, channel, regime, args.device)
        report = {"channel": channel, "training": regime, "train": training,
                  "eval": evaluate(model, cfg, channel, args.device)}
        if args.output:
            folder = args.output / f"{channel}-{regime}"
            folder.mkdir(parents=True)
            torch.save({"config": asdict(cfg), "channel": channel, "training": regime,
                        "model": model.state_dict()}, folder / "model.pt")
            (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
