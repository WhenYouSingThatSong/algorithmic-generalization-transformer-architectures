"""Natural graph trajectories. Paired models share graph, time, slot, old and injected symbols."""
from collections import Counter, defaultdict

import torch

from loop_grid.corruption import Swap
from .common import ratio
from .evaluate import generator, SPLIT_SEEDS
from .intervention import Planned


def donor_index(ids, fixed, slots, vocab, rng, *, any_slot, donor_valid):
    """One random matching donor per candidate symbol, without quadratic node-by-node comparisons."""
    b, n = ids.shape
    device = ids.device
    rows = torch.arange(b, device=device)
    if any_slot:
        source = torch.arange(b*n, device=device).expand(b, -1)
    else:
        source = rows[None, :] * n + slots[:, None]
    graph_ids = source // n
    usable = (graph_ids != rows[:, None]) & ~fixed.flatten()[source] & donor_valid.flatten()[source]
    values = ids.flatten()[source]
    # Shuffle once per recipient, then choose the first occurrence for each symbol.
    order = torch.rand(source.shape, generator=rng, device=device).argsort(-1)
    candidates = source.gather(1, order)
    symbols = values.gather(1, order)
    permitted = usable.gather(1, order)
    ranks = torch.arange(source.size(1), device=device).expand_as(source)
    first = torch.full((b, vocab), source.size(1), device=device, dtype=torch.long)
    first.scatter_reduce_(1, symbols, ranks.masked_fill(~permitted, source.size(1)), reduce="amin")
    available = first < source.size(1)
    return available, candidates.gather(1, first.clamp_max(source.size(1)-1))


@torch.no_grad()
def paired_probe(models, cfg, size, rounds, batches, split, device, *, natural_color=False, boundary=None):
    """Choose slots before seeing answers. An intact arm and all swap arms share each cohort."""
    cfg.validate_intervention()
    if cfg.batch_size < 2 or rounds < 2 or batches < 1:
        raise ValueError("A paired probe requires multiple graphs and at least two rounds.")
    if boundary is not None and not 1 <= boundary < rounds:
        raise ValueError("Probe boundary must leave a subsequent round.")
    task = cfg.task
    color = task.kind == "coloring"
    if natural_color and not color:
        raise ValueError("natural-color is a coloring probe")
    arm_names = ("conflict", "legal_change") if natural_color else ("error",)
    donor_filter = "correct_at_slot" if cfg.require_clean_donor else "free_slot"
    if natural_color:
        donor_filter = "solved_graph"
    data = generator(device, SPLIT_SEEDS[split])
    rng = generator(device, SPLIT_SEEDS[split]+3)
    counts, coverage = defaultdict(Counter), defaultdict(Counter)
    for model, _ in models.values():
        model.eval()
    for _ in range(batches):
        instance = task.sample(size, rounds, cfg.batch_size, data)
        g = instance.graph
        k = boundary or int(torch.randint(1, rounds, (), generator=rng, device=device))
        b, n = g.fixed.shape
        rows = torch.arange(b, device=device)
        slots = torch.rand(g.fixed.shape, generator=rng, device=device).masked_fill(g.fixed, -1).argmax(1)
        palette = torch.arange(task.vocab, device=device).expand(b, -1)
        trajectory, old, donors, choices, valid_donors = {}, {}, {}, {}, {}
        for name, (model, channel) in models.items():
            trajectory[name] = g.decode(model(g, rounds, channel))
            ids = trajectory[name][k-1]
            old[name] = ids[rows, slots]
            if color:
                local_ok = task.conflicts(g, ids) == 0
            else:
                local_ok = ids == instance.trace[k-1]
            recipient_ok = local_ok[rows, slots]
            if natural_color:
                recipient_ok = local_ok.all(1)
                donor_ok = recipient_ok[:, None].expand_as(ids)
            else:
                donor_ok = local_ok if cfg.require_clean_donor else torch.ones_like(local_ok)
            valid_donors[name] = donor_ok
            available, donors[name] = donor_index(ids, g.fixed, slots, task.vocab, rng,
                                                  any_slot=natural_color or cfg.cross_slot_pool, donor_valid=donor_ok)
            possible = available & recipient_ok[:, None] & (palette != old[name][:, None])
            if color:
                used = task.used_colors(g, ids)[rows, slots]
                choices[name] = {arm_names[0]: possible & used}
                if natural_color:
                    choices[name]["legal_change"] = possible & ~used
            else:
                if cfg.error_mode == "below_optimal":
                    possible &= palette < instance.solution[rows, slots, None]
                elif cfg.error_mode == "underestimate":
                    possible &= palette < old[name][:, None]
                elif cfg.error_mode == "overestimate":
                    possible &= palette > old[name][:, None]
                choices[name] = {"error": possible}
        cohorts = [(name, [name]) for name in models]
        if len(models) > 1:
            cohorts.append(("common", list(models)))
        rank = {arm: torch.rand(palette.shape, generator=rng, device=device) for arm in arm_names}
        for cohort, members in cohorts:
            shared_old = torch.stack([old[m] == old[members[0]] for m in members]).all(0)
            masks = {arm: torch.stack([choices[m][arm] for m in members]).all(0) for arm in arm_names}
            shared_donors = None
            if cohort == "common":
                first = trajectory[members[0]][k-1]
                valid = torch.stack([valid_donors[m] & (trajectory[m][k-1] == first) for m in members]).all(0)
                available, shared_donors = donor_index(first, g.fixed, slots, task.vocab, rng,
                                                       any_slot=natural_color or cfg.cross_slot_pool, donor_valid=valid)
                masks = {arm: values & available for arm, values in masks.items()}
            eligible = shared_old & torch.stack([x.any(1) for x in masks.values()]).all(0)
            coverage[cohort].update(sampled=b, eligible=int(eligible.sum()))
            if not eligible.any():
                continue
            mask = torch.zeros_like(g.fixed)
            mask[rows, slots] = eligible
            neighbor = (g.gather(mask) & g.weights.ne(0)).any(-1)
            unrelated = ~mask & ~neighbor & ~g.fixed & eligible[:, None]
            for m in members:
                model, channel = models[m]
                clean = trajectory[m]
                for arm in ("intact", *arm_names):
                    target = old[m]
                    pred = clean
                    if arm != "intact":
                        target = rank[arm].masked_fill(~masks[arm], -1).argmax(1)
                        donor_map = shared_donors if shared_donors is not None else donors[m]
                        index = donor_map[rows, target]
                        donor_graph, donor_slot = torch.zeros_like(clean[0]), torch.zeros_like(clean[0])
                        donor_graph[rows, slots], donor_slot[rows, slots] = index // n, index % n
                        event = Planned(Swap(k, mask, mask, donor_graph, donor_slot))
                        pred = g.decode(model(g, rounds, channel, event))
                    for t in range(k, rounds):
                        valid = task.conflicts(g, pred[t]) == 0 if color else pred[t] == instance.trace[t]
                        solved = valid.all(1) if color else (pred[t] == instance.solution).all(1)
                        record = counts[cohort, m, arm, t-k+1]
                        record.update(graphs=int(eligible.sum()), solved=int((eligible & solved).sum()),
                                      target_valid=int((eligible & valid[rows, slots]).sum()),
                                      identity_retained=int((eligible & (pred[t,rows,slots] == target)).sum()),
                                      unrelated_nodes=int(unrelated.sum()),
                                      unrelated_changed_from_boundary=int(((pred[t] != clean[k-1]) & unrelated).sum()),
                                      unrelated_different_from_intact=int(((pred[t] != clean[t]) & unrelated).sum()))
    results = []
    for (cohort, name, arm, offset), row in sorted(counts.items()):
        results.append(dict(cohort=cohort, model=name, arm=arm, rounds_after=offset, **row,
                            graph_solved_rate=ratio(row["solved"], row["graphs"]),
                            target_valid_rate=ratio(row["target_valid"], row["graphs"]),
                            identity_retained_rate=ratio(row["identity_retained"], row["graphs"]),
                            unrelated_changed_rate=ratio(row["unrelated_different_from_intact"], row["unrelated_nodes"])))
    return dict(split=split, size=size, rounds=rounds, after_round=boundary or "random", batch_size=cfg.batch_size,
                probe="natural-color" if natural_color else "paired-swap",
                perturbation=dict(mode="natural_color_swap" if natural_color else "semantic_swap",
                                  arms=["intact", *arm_names], after_round=boundary or "random", apply_to="all_eligible",
                                  error_mode=cfg.error_mode, cross_slot_pool=natural_color or cfg.cross_slot_pool,
                                  donor_filter=donor_filter,
                                  seed=SPLIT_SEEDS[split]+3),
                coverage={k: dict(**v, rate=ratio(v["eligible"], v["sampled"])) for k,v in coverage.items()}, results=results)
