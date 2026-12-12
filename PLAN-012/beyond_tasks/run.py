"""Train a loop, evaluate clean length generalization, or probe MR state exchange."""
import argparse
from collections import Counter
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
from beyond_tasks.intervention import MRExchange, candidate_pairs
from beyond_tasks.probe import probe
from beyond_tasks.eq_edit import TASKS, check_world, donor_states, log_edit, plan, writes
from author_c.training import ExchangeLog, recorded_run


SPLIT_SEEDS = {"dev": 31000019, "test": 41000029}


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


@torch.no_grad()
def score(model, world, length, budgets, batches, batch_size, rng, device, *, trajectory=False, with_loss=False):
    """Every budget is evaluated on exactly the same queries."""
    model.eval()
    correct = [0] * len(budgets)
    loss_sums = [0.] * len(budgets)
    paths = [Counter() for _ in budgets]
    lengths = torch.full((batch_size,), length, dtype=torch.long)
    device_lengths = lengths.to(device)
    for _ in range(batches):
        batch = world.sample(lengths, rng)
        tokens, answers = batch.tokens.to(device), batch.answers.to(device)
        for i, rounds in enumerate(budgets):
            if trajectory:
                logits, states = model(tokens, device_lengths, rounds, return_states=True)
                if model.mode == "mr":
                    writes = states[:, torch.arange(batch_size, device=device), device_lengths]
                else:
                    writes = model.final_norm(states[:, :, -1])
                matches = model.readout(writes).argmax(-1) == answers
                solved = torch.zeros_like(answers, dtype=torch.bool)
                lost = torch.zeros_like(solved)
                for k, now in enumerate(matches, 1):
                    paths[i]["correct", k] += int(now.sum())
                    paths[i]["first", k] += int((now & ~solved).sum())
                    lost |= solved & ~now
                    solved |= now
                paths[i]["lost"] += int(lost.sum())
                paths[i]["solved"] += int(solved.sum())
            else:
                logits = model(tokens, device_lengths, rounds)
            correct[i] += int((logits.argmax(-1) == answers).sum())
            if with_loss:
                loss_sums[i] += F.cross_entropy(logits, answers, reduction="sum").item()
    total = batches * batch_size
    output = [{"length": length, "hops": length - 1, "rounds": length if r is None else r,
             "correct": hits, "examples": total, "accuracy": hits / total}
            for r, hits in zip(budgets, correct)]
    if with_loss:
        for row, loss_sum in zip(output, loss_sums):
            row["answer_cross_entropy"] = loss_sum / total
    if trajectory:
        for row, path in zip(output, paths):
            t = row["rounds"]
            observed_after = path["solved"] - path["first", t]
            row["trajectory"] = [dict(round=k, correct=path["correct", k], accuracy=path["correct", k]/total,
                                      first_solved=path["first", k]) for k in range(1, t+1)]
            row.update(never_solved=total-path["solved"], observed_after_first_solve=observed_after,
                       lost_after_solving=path["lost"],
                       loss_rate_after_solving=path["lost"]/observed_after if observed_after else None)
    return output


def train(args):
    if args.command == "resume" or args.task_source == "authors":
        with recorded_run(args, "mr") as (settings, run):
            if run.step == settings.steps:
                return {"checkpoint": str(settings.output / "model.pt"), **run.saved["summary"]}
            return train_loop(settings, run)
    return train_loop(args)


def milestone_validation(model, world, device):
    rows = []
    for length in (6, 12, 16):
        rng = torch.Generator().manual_seed(SPLIT_SEEDS["dev"] + length)
        rows.extend(score(model, world, length, [None], 8, 32, rng, device, with_loss=True))
    return dict(split="dev", split_seed=SPLIT_SEEDS["dev"], batch_size=32, batches=8, results=rows)


def train_loop(args, run=None):
    dirty = args.training == "self_correction"
    author_mr = args.task_source == "authors"
    eq_edit = dirty and args.swap_mode == "eq_edit"
    if author_mr and args.mode != "mr":
        raise ValueError("The author-task entry uses MR.")
    if eq_edit and (not author_mr or args.task not in TASKS or args.site != "eq"
                    or args.require_decoded or args.after_round is not None or args.position is not None
                    or args.timing != "random" or args.prefix_step != 1 or args.max_length < 4):
        raise ValueError("Use authors MR, EQ and per-example random boundaries on a supported task.")
    if author_mr and dirty and not eq_edit and (args.require_decoded or args.swap_mode != "semantic_swap"
                                or args.site != "prefix_pos" or args.position not in (None, args.prefix_step)):
        raise ValueError("Author D swaps the oracle-mismatched prefix position without a native-readout filter.")
    if dirty and (args.mode != "mr" or args.batch_size < 2):
        raise ValueError("Self-correction requires MR and batch size >= 2.")
    if not 0 <= args.swap_probability <= 1 or not math.isfinite(args.noise_scale) or args.noise_scale < 0:
        raise ValueError("Invalid intervention probability or noise scale.")
    if dirty and (args.prefix_step + 1 >= args.max_length or (args.after_round or 1) >= args.max_length):
        raise ValueError("The final training length leaves no eligible prefix, suffix or boundary.")
    if dirty and args.position is not None and not 0 <= args.position < args.max_length:
        raise ValueError("The selected prefix position is outside all training inputs.")
    if not 2 <= args.start_length <= args.max_length:
        raise ValueError("Require 2 <= start-length <= max-length")
    if not math.isfinite(args.lr) or args.lr <= 0 or not 0 < args.threshold <= 1:
        raise ValueError("Expected a positive learning rate and a threshold in (0, 1].")
    if run is None and args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    torch.manual_seed(args.seed)
    data = torch.Generator().manual_seed(args.seed)
    schedule = torch.Generator().manual_seed(args.seed + 1)
    validation = torch.Generator().manual_seed(args.seed + 2)
    noise = torch.Generator().manual_seed(args.seed + 3)
    max_grad_norm = 0.
    saved = run.saved if run else None
    previous = saved["summary"] if saved else {}
    dose = ExchangeLog(previous)
    pair_counts = Counter(previous.get("candidate_pairs", {}))
    world = World(**saved["world"]) if saved else make_world(args.task, args.world_seed, args.task_source)
    if eq_edit:
        check_world(world)
    cfg = ModelConfig(args.mode, args.width, args.heads, args.layers)
    model = BeyondLoop(world.symbols, cfg).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    curriculum_steps = (args.max_length - args.start_length) * args.curriculum_every
    scheduler = None
    if author_mr and args.steps > curriculum_steps:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.steps - curriculum_steps, eta_min=0.0)
    cap = args.start_length
    longest_seen = 0
    generators = dict(data=data, schedule=schedule, validation=validation, noise=noise)
    if saved:
        run.restore(model, optimizer, scheduler, generators)
        cap = saved["summary"]["curriculum_cap"]
        longest_seen = saved["summary"]["max_length_seen"]
        max_grad_norm = saved["summary"]["max_grad_norm"]
    settings = {k: v for k, v in vars(args).items() if k not in ("command", "output")}
    settings.update(optimizer="AdamW", weight_decay=0.01,
                    grad_clip_norm=1.0 if author_mr else None,
                    lr_schedule="cosine_at_max_length" if author_mr else "constant")
    for step in range((run.step if run else 0) + 1, args.steps + 1):
        model.train()
        used_cap = cap
        lengths = torch.randint(2, cap + 1, (args.batch_size,), generator=data)
        longest_seen = max(longest_seen, int(lengths.max()))
        batch = world.sample(lengths, data)
        rounds = None
        if cfg.mode == "dr":
            rounds = int(torch.poisson(torch.tensor(4.0), generator=schedule).clamp(2, 8))
        optimizer.zero_grad(set_to_none=True)
        event = None
        if eq_edit:
            edit = plan(world, batch, noise, args.swap_probability)
            if edit is not None:
                values, _ = donor_states(model, edit, args.device)
                event = writes(edit, values)
        elif dirty:
            last = int(lengths.max()) - 1
            boundary = args.after_round
            if boundary is None:
                if args.timing == "random":
                    boundary = int(torch.randint(1, last + 1, (), generator=noise))
                else:
                    boundary = last if args.timing == "late" else (last + 1) // 2
            candidates, counts = candidate_pairs(world, batch, args.prefix_step,
                                                  same_state=args.swap_mode == "same_state_swap")
            pair_counts.update(counts)
            event = MRExchange(batch, args.prefix_step, args.site, boundary, candidates, args.swap_probability,
                               noise, mode=args.swap_mode, require_decoded=args.require_decoded,
                               noise_scale=args.noise_scale, position=args.position, observe_readout=author_mr)
        logits = model(batch.tokens.to(args.device), lengths.to(args.device), rounds, intervention=event)
        if eq_edit:
            log_edit(dose, step, model, batch, edit, event, args.task)
        elif event is not None:
            dose.add(step, boundary, event.counts)
        loss = F.cross_entropy(logits, batch.answers.to(args.device))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        loss.backward()
        if author_mr:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        else:
            grads = [p.grad.detach().norm() for p in model.parameters() if p.grad is not None]
            grad_norm = float(torch.stack(grads).norm())
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"Nonfinite gradient at step {step}")
        max_grad_norm = max(max_grad_norm, grad_norm)
        last_update_lr = optimizer.param_groups[0]["lr"]
        optimizer.step()
        if scheduler is not None and cap == args.max_length:
            scheduler.step()
        if cap < args.max_length and step < args.steps:
            if cfg.mode == "mr" and step % args.curriculum_every == 0:
                cap += 1
            elif cfg.mode == "dr" and step % args.check_every == 0:
                gate = score(model, world, cap, [8], args.check_batches, args.batch_size, validation, args.device)
                if gate[0]["accuracy"] >= args.threshold:
                    cap += 1

        if run:
            run.observe(loss.item(), grad_norm, last_update_lr)
            if step % 100 == 0:
                print(f"step {step} loss {loss.item():.5f} cap {used_cap} lr {last_update_lr:.5g}",
                      file=sys.stderr, flush=True)
                if dirty:
                    print(json.dumps(dict(step=step, last_100=dict(dose.windows[step - 99]))),
                          file=sys.stderr, flush=True)
        if step != args.steps and (run is None or not run.due(step)):
            continue
        summary = dict(last_loss=loss.item(), curriculum_cap=cap, max_length_seen=longest_seen, steps=step,
                       last_update_lr=last_update_lr, lr_after_training=optimizer.param_groups[0]["lr"],
                       last_grad_norm=grad_norm, max_grad_norm=max_grad_norm,
                       **dose.report(), candidate_pairs=dict(pair_counts))
        checkpoint = {"task": args.task, "world": asdict(world), "config": asdict(cfg),
                      "model": model.state_dict(), "settings": settings, "summary": summary}
        if run:
            run.record(step, checkpoint, model, optimizer, scheduler, generators,
                       lambda: milestone_validation(model, world, args.device),
                       curriculum_cap_used=used_cap, curriculum_cap_next=cap, max_length_seen=longest_seen,
                       **({"interventions_cumulative": dict(dose.total)} if dirty else {}),
                       last_update_lr=last_update_lr, last_loss=loss.item(), last_grad_norm=grad_norm)
        else:
            args.output.mkdir(parents=True, exist_ok=False)
            partial = args.output / "model.pt.partial"
            torch.save(checkpoint, partial)
            partial.replace(args.output / "model.pt")
    return {"checkpoint": str(args.output / "model.pt"), "source": world.source, **summary}


def evaluate(args):
    if args.command == "eval" and min(args.lengths) < 2:
        raise ValueError("Real input length includes the initial state and at least one operation.")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = ModelConfig(**saved["config"])
    world = World(**saved["world"])
    model = BeyondLoop(world.symbols, cfg).to(args.device)
    model.load_state_dict(saved["model"])
    if args.command == "probe":
        return dict(task=saved["task"], training=saved["settings"].get("training", "normal"),
                    **probe(model, world, args, saved["summary"]["max_length_seen"], args.device,
                    training_requires_decoded=saved["settings"].get("require_decoded", True)))
    budgets = args.rounds or ([None] if cfg.mode == "mr" else [8])
    results = []
    base_seed = SPLIT_SEEDS[args.split]
    for length in args.lengths:
        rng = torch.Generator().manual_seed(base_seed + length)
        results.extend(score(model, world, length, budgets, args.batches, args.batch_size, rng, args.device,
                             trajectory=args.trajectory, with_loss=True))
    return {"task": saved["task"], "model": cfg.mode, "source": world.source,
            "training": saved["settings"].get("training", "normal"),
            "world_seed": saved["settings"]["world_seed"],
            "train_max_length_seen": saved["summary"]["max_length_seen"], "split": args.split,
            "split_seed": base_seed, "batch_size": args.batch_size, "probe": "clean",
            "perturbation": {"mode": "none"}, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List all 22 paper presets")
    fit = commands.add_parser("train")
    fit.add_argument("--task", required=True, choices=PRESETS)
    fit.add_argument("--task-source", choices=("plan012", "authors"), default="plan012")
    fit.add_argument("--mode", choices=("mr", "dr"), default="mr")
    fit.add_argument("--training", choices=("normal", "self_correction"), default="normal")
    fit.add_argument("--swap-probability", type=float, default=.25)
    fit.add_argument("--site", choices=("eq", "prefix_pos", "prefix_slice"), default="prefix_pos")
    fit.add_argument("--prefix-step", type=positive, default=1)
    fit.add_argument("--position", type=int, help="Prefix token index, independently of the reference step.")
    fit.add_argument("--after-round", type=positive)
    fit.add_argument("--timing", choices=("random", "mid", "late"), default="random")
    fit.add_argument("--swap-mode", choices=("semantic_swap", "same_state_swap", "gaussian_noise", "eq_edit"), default="semantic_swap")
    fit.add_argument("--noise-scale", type=float, default=1.)
    fit.add_argument("--require-decoded", action=argparse.BooleanOptionalAction, default=None,
                     help="Require both native readouts to match their reference prefix. Disable for oracle-only pairing.")
    fit.add_argument("--output", type=Path, required=True, help="New checkpoint directory")
    fit.add_argument("--record-every", type=positive, default=5000, help="Clean author MR validation/snapshot interval")
    fit.add_argument("--width", type=positive, default=256)
    fit.add_argument("--heads", type=positive, default=2)
    fit.add_argument("--layers", type=positive, default=3)
    fit.add_argument("--steps", type=positive, help="Defaults: authors 100000, plan012 12000.")
    fit.add_argument("--lr", type=float, help="Defaults: authors 1e-4, plan012 3e-4.")
    fit.add_argument("--seed", type=int, default=17)
    fit.add_argument("--world-seed", type=int, default=42)
    fit.add_argument("--start-length", type=positive, default=3)
    fit.add_argument("--max-length", type=positive, default=12)
    fit.add_argument("--curriculum-every", type=positive, default=1000, help="MR steps per length increment")
    fit.add_argument("--check-every", type=positive, default=100, help="DR steps between curriculum checks")
    fit.add_argument("--check-batches", type=positive, default=4)
    fit.add_argument("--threshold", type=float, default=0.95)
    resume = commands.add_parser("resume", help="Continue an author MR run from its latest complete snapshot")
    resume.add_argument("output", type=Path)
    resume.add_argument("--device", help="Defaults to the device recorded when the run started")
    test = commands.add_parser("eval")
    test.add_argument("checkpoint", type=Path)
    test.add_argument("--lengths", nargs="+", type=positive, required=True)
    test.add_argument("--rounds", nargs="+", type=positive, help="Fixed budgets. Defaults: MR=n, DR=8.")
    test.add_argument("--batches", type=positive, default=8)
    test.add_argument("--trajectory", action="store_true", help="Record clean per-round endpoint accuracy and relapse.")
    test.add_argument("--split", choices=("dev", "test"), default="dev")
    diagnostic = commands.add_parser("probe", help="Three-endpoint exchange and natural donor availability")
    diagnostic.add_argument("checkpoint", type=Path)
    diagnostic.add_argument("--length", type=positive, required=True)
    diagnostic.add_argument("--prefix-step", type=positive, default=1)
    diagnostic.add_argument("--sites", nargs="+", choices=("eq", "prefix_pos", "prefix_slice"), default=["eq", "prefix_pos"])
    diagnostic.add_argument("--positions", type=int, nargs="+", help="Prefix token indices; defaults to prefix-step.")
    diagnostic.add_argument("--rounds", type=positive)
    diagnostic.add_argument("--after-round", type=positive, nargs="+")
    diagnostic.add_argument("--pool-cap", type=positive)
    diagnostic.add_argument("--require-decoded", action="store_true")
    diagnostic.add_argument("--split", choices=("dev", "test"), default="dev")
    diagnostic.add_argument("--batches", type=positive, default=8)
    for cmd in (fit, test, diagnostic):
        cmd.add_argument("--batch-size", type=positive, default=None if cmd is fit else 32,
                         help="Training defaults: authors 64, plan012 32. Evaluation default: 32.")
        cmd.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.command == "list":
        print("\n".join(PRESETS))
    else:
        if args.command == "train":
            author_mr = args.task_source == "authors"
            if args.require_decoded is None:
                args.require_decoded = not (author_mr and args.training == "self_correction")
            if args.steps is None:
                args.steps = 100000 if author_mr else 12000
            if args.lr is None:
                args.lr = 1e-4 if author_mr else 3e-4
            if args.batch_size is None:
                args.batch_size = 64 if author_mr else 32
        report = train(args) if args.command in ("train", "resume") else evaluate(args)
        print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
