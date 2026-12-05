"""Train and evaluate graph-local loops; see README.md for command examples."""
import argparse
from collections import Counter, defaultdict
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
from graph_tasks.paired import paired_probe

PRESETS = Path(__file__).resolve().with_name("configs")


def train(cfg, channel, regime, device):
    cfg.validate()
    if regime == "self_correction" and channel != "continuous" and cfg.swap_mode == "gaussian_noise":
        raise ValueError("Gaussian noise requires a continuous graph model.")
    if regime == "self_correction" and cfg.rounds < 2:
        raise ValueError("Self-correction training requires at least two rounds.")
    torch.manual_seed(cfg.seed)
    graph_rng = generator(device, cfg.seed)
    swap_rng = generator(device, cfg.seed + 1)
    model = GraphLoop(cfg.task, cfg.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    events = Counter()
    by_round = defaultdict(Counter)
    by_training_window = defaultdict(Counter)
    frequencies = torch.zeros(cfg.task.vocab, dtype=torch.long, device=device) if cfg.task.kind == "path" else None
    max_grad_norm = 0.0
    for step in range(cfg.steps):
        instance = cfg.task.sample(cfg.size, cfg.rounds, cfg.batch_size, graph_rng)
        if frequencies is not None:
            supervised = instance.trace[:, ~instance.graph.fixed]
            frequencies += torch.bincount(supervised.flatten(), minlength=cfg.task.vocab)
        event = (Intervention(cfg.task, instance, cfg.rounds, cfg.swap_probability, swap_rng, cfg.swap_after_round, cfg=cfg)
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
            detail = dict(graphs=cfg.batch_size, available=event.available, requested=int(event.swap.requested.sum()),
                          applied=int(event.swap.applied.sum()), **event.errors)
            detail["remaining_rounds_sum"] = (cfg.rounds - event.after_round) * detail["applied"]
            events.update(detail)
            by_round[event.after_round].update(detail)
            by_training_window[step // 100 * 100 + 1].update(detail)
    runtime = {"torch_version": str(torch.__version__), "device": str(next(model.parameters()).device),
               "cpu_threads": torch.get_num_threads(),
               "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
    return model, {"steps": cfg.steps, "last_batch_loss": loss.item(), "last_loss": loss.item(), "last_grad_norm": grad_norm,
                   "avg_remaining_rounds": events["remaining_rounds_sum"]/events["applied"] if events["applied"] else None,
                   "max_grad_norm": max_grad_norm, "interventions": dict(events), "runtime": runtime,
                   "by_round": {k: dict(v) for k, v in by_round.items()},
                   "by_training_window": {k: dict(v) for k, v in by_training_window.items()},
                   "training_label_counts": frequencies.tolist() if frequencies is not None else None}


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
    fit.add_argument("--layers", type=int)
    fit.add_argument("--width", type=int)
    fit.add_argument("--seed", type=int)
    fit.add_argument("--output", type=Path, help="New directory for the checkpoint and ID metrics.")
    test = commands.add_parser("eval")
    test.add_argument("checkpoint", type=Path)
    test.add_argument("--split", choices=SPLIT_SEEDS, default="dev")
    test.add_argument("--batches", type=int)
    test.add_argument("--probe", choices=("clean", "swap", "local-color", "natural-color", "paired-swap"), default="clean")
    test.add_argument("--compare", type=Path, help="Second checkpoint evaluated on common events.")
    test.add_argument("--min-frequency", type=int, default=1)
    test.add_argument("--edge-max", type=int, help="Sample path edges up to this trained embedding index.")
    test.add_argument("--edge-probability", type=float, help="Change graph-coloring test density.")
    test.add_argument("--clue-fraction", type=float, help="Change the fraction of fixed coloring clues at evaluation.")
    for p in (fit, test):
        p.add_argument("--swap-mode", choices=("semantic_swap", "same_readout_swap", "gaussian_noise"))
        p.add_argument("--swap-probability", type=float)
        p.add_argument("--noise-scale", type=float)
        p.add_argument("--error-mode", choices=("any", "below_optimal", "underestimate", "overestimate"))
        p.add_argument("--require-clean-donor", action="store_true", default=None)
        p.add_argument("--cross-slot-pool", action="store_true", default=None)
        p.add_argument("--after-round", type=int)
        p.add_argument("--size", type=int, help="Grid side (path) or vertex count (coloring).")
        p.add_argument("--rounds", type=int)
        p.add_argument("--batch-size", type=int)
        p.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.command == "train":
        cfg = read_config(args.config or PRESETS / (args.task + ".yaml"))
        overrides = {k: getattr(args, k) for k in ("size", "rounds", "batch_size", "steps", "seed", "swap_mode",
                                                    "swap_probability", "noise_scale", "error_mode", "require_clean_donor", "cross_slot_pool")
                     if getattr(args, k) is not None}
        if args.after_round is not None:
            overrides["swap_after_round"] = args.after_round
        overrides["model"] = replace(cfg.model, **{k: getattr(args, k) for k in ("width", "layers") if getattr(args, k) is not None})
        cfg = replace(cfg, **overrides)
        if args.output is not None and args.output.exists():
            parser.error(f"Output directory already exists: {args.output}")
        model, training = train(cfg, args.channel, args.training, args.device)
        evaluation = evaluate(model, cfg, args.channel, cfg.size, cfg.rounds, cfg.eval_batches, "id", args.device,
                              label_counts=training["training_label_counts"])
        report = {"task": cfg.task.kind, "channel": args.channel, "training": args.training,
                  "train": training, "evaluation": evaluation}
        if args.output is not None:
            args.output.mkdir(parents=True)
            torch.save({"config": cfg.as_dict(), "channel": args.channel, "training": args.training,
                        "model": model.state_dict(), "training_label_counts": training["training_label_counts"]},
                       args.output / "model.pt")
            (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    else:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        cfg = Config.from_dict(state["config"])
        original_task = cfg.task
        train_bound = original_task.distance_bound(cfg.size) if original_task.kind == "path" else None
        # Evaluation defines its own intervention, even for older or control-trained checkpoints.
        cfg = replace(cfg, swap_mode=args.swap_mode or Config.swap_mode,
                      swap_probability=Config.swap_probability if args.swap_probability is None else args.swap_probability,
                      noise_scale=Config.noise_scale if args.noise_scale is None else args.noise_scale,
                      error_mode=args.error_mode or Config.error_mode, require_clean_donor=bool(args.require_clean_donor),
                      cross_slot_pool=bool(args.cross_slot_pool), swap_after_round=args.after_round)
        cfg.validate_intervention()
        if args.probe != "swap" and any(x is not None for x in (args.swap_mode, args.swap_probability, args.noise_scale)):
            parser.error("--swap-mode, --swap-probability and --noise-scale apply only to --probe swap.")
        if args.noise_scale is not None and cfg.swap_mode != "gaussian_noise":
            parser.error("--noise-scale requires --swap-mode gaussian_noise.")
        if args.probe not in ("swap", "paired-swap") and (
            cfg.error_mode != "any" or cfg.cross_slot_pool or cfg.require_clean_donor
        ):
            parser.error("Candidate filters apply only to --probe swap or paired-swap.")
        if args.after_round is not None and args.probe not in ("swap", "paired-swap", "natural-color"):
            parser.error("--after-round requires a cross-round intervention.")
        if args.edge_max is not None:
            if original_task.kind != "path" or not 1 <= args.edge_max <= original_task.edge_max:
                parser.error("--edge-max must use positive trained path edge indices.")
            cfg = replace(cfg, task=replace(cfg.task, edge_max=args.edge_max))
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
        model = GraphLoop(original_task, cfg.model).to(args.device)
        model.load_state_dict(state["model"])
        inputs = (model, cfg, state["channel"], size, rounds, batches, args.split, args.device)
        if args.compare and args.probe not in ("natural-color", "paired-swap"):
            parser.error("--compare requires natural-color or paired-swap")
        if args.probe in ("natural-color", "paired-swap"):
            models = {"primary": (model, state["channel"])}
            if args.compare:
                other = torch.load(args.compare, map_location=args.device, weights_only=True)
                other_cfg = Config.from_dict(other["config"])
                if other_cfg.task != original_task:
                    parser.error("Compare checkpoints with the same training task configuration.")
                other_model = GraphLoop(other_cfg.task, other_cfg.model).to(args.device)
                other_model.load_state_dict(other["model"])
                models["comparison"] = (other_model, other["channel"])
            evaluation = paired_probe(models, cfg, size, rounds, batches, args.split, args.device,
                                      natural_color=args.probe == "natural-color", boundary=cfg.swap_after_round)
            evaluation["primary_checkpoint"] = str(args.checkpoint)
            if args.compare:
                evaluation["comparison_checkpoint"] = str(args.compare)
                evaluation["comparison_training"] = other["training"]
        elif args.probe == "local-color":
            evaluation = local_color_probe(*inputs)
        else:
            evaluation = evaluate(*inputs, swapped=args.probe == "swap", label_counts=state.get("training_label_counts"),
                                  min_frequency=args.min_frequency, training_bound=train_bound)
        report = {"task": cfg.task.kind, "channel": state["channel"], "training": state["training"],
                  "evaluation": evaluation}
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
