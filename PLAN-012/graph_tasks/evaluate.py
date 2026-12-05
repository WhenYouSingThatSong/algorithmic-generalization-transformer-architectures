from collections import Counter
from dataclasses import asdict

import torch

from .coloring import Coloring
from .common import ratio
from .intervention import Intervention


# Held-out procedural streams independent of initialization and training seeds.
SPLIT_SEEDS = {"id": 21000011, "dev": 31000019, "test": 41000029}


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def completion_summary(first_rounds, budget):
    """Round numbers start at one. Zero internally means unobserved within budget."""
    first_counts = Counter(first for first, _ in first_rounds)
    total = len(first_rounds)
    observed_after = total - first_counts[0] - first_counts[budget]
    lost = sum(lost_round > 0 for _, lost_round in first_rounds)
    return {
        "graphs": total,
        "first_solved_counts": [first_counts[t] for t in range(1, budget + 1)],
        "never_solved": first_counts[0], "never_solved_rate": ratio(first_counts[0], total),
        "observed_after_first_solve": observed_after, "lost_after_solving": lost,
        "loss_rate_after_solving": ratio(lost, observed_after),
        "by_graph": [{"first_solved_round": first or None, "first_lost_round": lost_round or None}
                     for first, lost_round in first_rounds],
    }


@torch.no_grad()
def evaluate(model, cfg, channel, size, rounds, batches, split, device, swapped=False):
    if rounds < 1 or batches < 1 or (swapped and rounds < 2):
        raise ValueError("Invalid evaluation budget; swaps need at least two rounds.")
    task = cfg.task
    task.validate(size)
    data = generator(device, SPLIT_SEEDS[split])
    noise = generator(device, SPLIT_SEEDS[split] + 1)
    model.eval()
    names = ("clean", "swapped") if swapped else ("clean",)
    records = {name: [Counter() for _ in range(rounds)] for name in names}
    first_rounds = {name: [] for name in names}
    events = Counter()
    for _ in range(batches):
        instance = task.sample(size, rounds, cfg.batch_size, data)
        graph = instance.graph
        for name in names:
            event = (Intervention(task, instance, rounds, cfg.swap_probability, noise, cfg.swap_after_round)
                     if name == "swapped" else None)
            logits = model(graph, rounds, channel, event)
            ids = graph.decode(logits)
            prev = graph.initial
            seen_error = torch.zeros(prev.size(0), dtype=torch.bool, device=device)
            first_solved = prev.new_zeros(prev.size(0))
            first_lost = torch.zeros_like(first_solved)
            if instance.trace is not None:
                above_id_bound = (~graph.fixed) & (instance.solution > task.distance_bound(cfg.size))
            for t in range(rounds):
                if instance.trace is not None:
                    counts = task.round_counts(instance, t, ids[t], prev)
                    solved = ids[t].eq(instance.solution).all(-1)
                    off_trace = (ids[t] != instance.trace[t]).any(-1)
                    records[name][t].update(first_readout_error_graphs=(off_trace & ~seen_error).sum().item(),
                                            graphs_seen=off_trace.numel(),
                                            final_distance_above_id_bound=above_id_bound.sum().item(),
                                            correct_above_id_bound=(ids[t].eq(instance.solution) & above_id_bound).sum().item())
                    seen_error |= off_trace
                else:
                    conflicts = task.conflicts(graph, ids[t])
                    counts = task.round_counts(instance, t, ids[t], prev, node_conflicts=conflicts)
                    solved = conflicts.eq(0).all(-1)
                records[name][t].update(counts)
                first_lost.masked_fill_((first_solved > 0) & ~solved & (first_lost == 0), t + 1)
                first_solved.masked_fill_(solved & (first_solved == 0), t + 1)
                prev = ids[t]
                if event is not None and t + 1 == event.after_round:
                    prev = event.swap.replace(prev)
            first_rounds[name].extend(torch.stack((first_solved, first_lost), dim=1).tolist())
            if event is not None:
                swap = event.swap
                applied = swap.applied
                events.update(requested=swap.requested.sum().item(), applied=applied.sum().item())
                for label, t in (("next", event.after_round), ("last", rounds - 1)):
                    if isinstance(task, Coloring):
                        okay = task.conflicts(graph, ids[t]) == 0
                    else:
                        okay = ids[t] == instance.trace[t]
                    events[label + "_correct_at_applied"] += (okay & applied).sum().item()
    report = {"size": size, "rounds": rounds, "split": split, "data_seed": SPLIT_SEEDS[split],
              "batches": batches, "batch_size": cfg.batch_size, "task_parameters": asdict(task)}
    if not isinstance(task, Coloring):
        report["training_grid_side"] = cfg.size
        report["training_distance_bound"] = task.distance_bound(cfg.size)
    for name in names:
        report[name] = [{"round": t, **counts, **task.scores(counts)}
                        for t, counts in enumerate(records[name], 1)]
    report["completion"] = {name: completion_summary(first_rounds[name], rounds) for name in names}
    if swapped:
        report["interventions"] = dict(events)
    return report


@torch.no_grad()
def local_color_probe(model, cfg, channel, size, rounds, batches, split, device):
    """Restart from a legal symbolic coloring and paired single-vertex alternatives."""
    task = cfg.task
    if not isinstance(task, Coloring) or min(rounds, batches) < 1:
        raise ValueError("local-color requires the coloring task and positive budgets.")
    data = generator(device, SPLIT_SEEDS[split])
    rng = generator(device, SPLIT_SEEDS[split] + 2)
    model.eval()
    records = {arm: [Counter() for _ in range(rounds)] for arm in ("intact", "conflict", "legal_change")}
    total = 0
    for _ in range(batches):
        instance = task.sample(size, rounds, cfg.batch_size, data)
        g, witness = instance.graph, instance.solution
        used = task.used_colors(g, witness)
        palette = torch.arange(task.colors, device=device)
        alternative = ~used & (palette != witness[..., None])
        damageable = ~g.fixed & used.any(-1)
        comparable = damageable & alternative.any(-1)
        paired = comparable.any(-1)
        eligible = torch.where(paired[:, None], comparable, damageable)
        total += witness.size(0)
        b = torch.arange(witness.size(0), device=device)
        slots = torch.rand(witness.shape, generator=rng, device=device).masked_fill(~eligible, -1).argmax(-1)
        for arm in records:
            keep = paired if arm == "legal_change" else damageable.any(-1)
            start = witness.clone()
            if arm != "intact":
                choices = (used if arm == "conflict" else alternative)[b, slots]
                priority = torch.rand(choices.shape, generator=rng, device=device)
                replacement = priority.masked_fill(~choices, -1).argmax(-1)
                start[b[keep], slots[keep]] = replacement[keep]
            ids = g.decode(model(g, rounds, channel, start=start))
            for t, pred in enumerate(ids):
                conflicts = task.conflicts(g, pred)
                locally_valid = conflicts[b, slots].eq(0)
                retained = pred[b, slots].eq(start[b, slots])
                records[arm][t].update(
                    eligible_graphs=keep.sum().item(),
                    locally_valid=(locally_valid & keep).sum().item(),
                    globally_valid=(conflicts.eq(0).all(-1) & keep).sum().item(),
                    selected_color_retained=(retained & keep).sum().item(),
                    paired_graphs=paired.sum().item(), paired_locally_valid=(locally_valid & paired).sum().item(),
                    paired_color_retained=(retained & paired).sum().item(),
                    recolored_vertices=((pred != start) & keep[:, None]).sum().item())
    result = {"size": size, "rounds": rounds, "split": split, "data_seed": SPLIT_SEEDS[split],
              "batches": batches, "batch_size": cfg.batch_size, "task_parameters": asdict(task),
              "graphs_sampled": total}
    for arm, counts in records.items():
        result[arm] = [{"round": t, **c, "local_valid_rate": ratio(c["locally_valid"], c["eligible_graphs"])}
                       for t, c in enumerate(counts, 1)]
    return result
