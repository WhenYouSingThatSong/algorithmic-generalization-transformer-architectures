"""Separate deliberately constructed three-endpoint trials from in-batch donor availability."""
from collections import Counter, defaultdict

import torch

from .tasks import Batch
from .intervention import MRExchange, candidate_pairs, continuations


def three_endpoint_batch(world, length, step, count, rng):
    """Rejection-sample independent pairs; never retry indefinitely on sparse worlds."""
    tokens, traces, targets = [], [], []
    stats = Counter()
    for _ in range(32):
        remaining = count - len(targets)
        if not remaining:
            break
        draws = max(remaining, 16)
        q = world.sample(torch.full((2 * draws,), length), rng)
        r = torch.arange(draws)
        d = r + draws
        cf, legal = continuations(world, q, step, r, d)
        diff = q.trace[r, step] != q.trace[d, step]
        same_end = cf == q.answers[r]
        accepted = diff & legal & ~same_end & (q.answers[r] != q.answers[d]) & (cf != q.answers[d])
        stats.update(drawn=draws, different_prefix_states=int(diff.sum()),
                     illegal_after_different_prefix=int((diff & ~legal).sum()),
                     coalesced_after_different_prefix=int((diff & legal & same_end).sum()),
                     qualified=int(accepted.sum()))
        keep = accepted.nonzero().flatten()[:remaining]
        tokens.extend(torch.stack((q.tokens[keep], q.tokens[keep + draws]), 1).unbind())
        traces.extend(torch.stack((q.trace[keep], q.trace[keep + draws]), 1).unbind())
        targets.extend(cf[keep].tolist())
    stats["used"] = len(targets)
    if not targets:
        return None, None, stats
    return Batch(torch.cat(tokens), torch.full((2 * len(targets),), length), torch.cat(traces)), torch.tensor(targets), stats


def summarize_outcomes(counts):
    total = counts["events"]
    rate = lambda value: value / total if total else None
    names = ("recipient", "donor", "counterfactual", "other")
    return dict(events=total, **{name: counts[name] for name in names},
                rates={name: rate(counts[name]) for name in names},
                mean_probability_change={name: rate(counts[name + "_delta"]) for name in names[:3]})


def outcomes(clean, changed, labels, mask):
    old, new, goals = clean[mask], changed[mask], labels[mask]
    hit = new.argmax(1)[:, None] == goals
    delta = (new.softmax(-1) - old.softmax(-1)).gather(1, goals)
    stats = Counter(events=len(goals), other=int((~hit.any(1)).sum()))
    for i, name in enumerate(("recipient", "donor", "counterfactual")):
        stats[name] = int(hit[:, i].sum())
        stats[name + "_delta"] = float(delta[:, i].sum())
    return stats


@torch.no_grad()
def probe(model, world, args, trained_length, device, *, training_requires_decoded=True):
    if model.mode != "mr" or not 1 <= args.prefix_step < args.length - 1:
        raise ValueError("MR probe needs at least one operation on each side of the cut.")
    if args.batch_size < 2:
        raise ValueError("Donor-pool assessment requires batch size >= 2.")
    budget = args.rounds or args.length
    boundaries = sorted(set(args.after_round or [max(1, budget // 2)]))
    if any(k >= budget for k in boundaries):
        raise ValueError("Every exchange must precede the final pass.")
    cap = args.pool_cap or trained_length
    if cap < 2:
        raise ValueError("pool-cap must be >= 2")
    seed = 31000019 if args.split == "dev" else 41000029
    pair_rng = torch.Generator().manual_seed(seed + args.length)
    pool_rng = torch.Generator().manual_seed(seed + 1)
    exchange_rng = torch.Generator().manual_seed(seed + 2)
    sites = list(dict.fromkeys(args.sites))
    positions = list(dict.fromkeys(args.positions or [args.prefix_step]))
    if any(pos < 0 or pos >= args.length for pos in positions):
        raise ValueError("Each prefix position must identify a real input.")
    keys = [(boundary, site, pos) for boundary in boundaries for site in sites
            for pos in ([None] if site == "eq" else positions)]
    stats = {key: defaultdict(Counter) for key in keys}
    constructions, pair_stats = Counter(), Counter()
    model.eval()
    for _ in range(args.batches):
        lengths = torch.randint(2, cap + 1, (args.batch_size,), generator=pool_rng)
        q = world.sample(lengths, pool_rng)
        candidates, log = candidate_pairs(world, q, args.prefix_step)
        pair_stats.update(log)
        triple_candidates, _ = candidate_pairs(world, q, args.prefix_step, three=True)
        _, natural_states = model(q.tokens.to(device), lengths.to(device), return_states=True)
        for k, site, pos in keys:
            for label, pool, decoded_filter in (("pool", candidates, training_requires_decoded),
                                                ("triple_pool", triple_candidates, args.require_decoded)):
                event = MRExchange(q, args.prefix_step, site, k, pool, 1., exchange_rng,
                                   require_decoded=decoded_filter, position=pos)
                if k < len(natural_states):
                    event.apply(natural_states[k-1], lengths, model.readout)
                stats[k, site, pos][label].update(event.counts)
        q, cf, counts = three_endpoint_batch(world, args.length, args.prefix_step, args.batch_size, pair_rng)
        constructions.update(counts)
        if q is None:
            continue
        n = len(cf)
        r = torch.arange(0, 2 * n, 2)
        d = r + 1
        directed = torch.zeros(2 * n, 2 * n, dtype=torch.bool)
        directed[r, d] = True
        tokens, lens = q.tokens.to(device), q.lengths.to(device)
        clean, states = model(tokens, lens, budget, return_states=True)
        correct = clean.argmax(-1).cpu() == q.answers
        labels = torch.stack((q.answers[r], q.answers[d], cf), 1).to(device)
        for k, site, pos in keys:
            entry = stats[k, site, pos]
            address = args.length if site == "eq" else pos
            decoded = model.readout(states[k-1, :, address]).argmax(-1).cpu() == q.trace[:, args.prefix_step]
            entry["reads"].update(examples=2*n, correct=int(decoded.sum()))
            event = MRExchange(q, args.prefix_step, site, k, directed, 1., exchange_rng,
                               require_decoded=args.require_decoded, position=pos)
            changed = model(tokens, lens, budget, intervention=event)
            applied = torch.zeros(2*n, dtype=torch.bool)
            applied[event.rows] = True
            for label, mask in (("all_applied", applied[r]),
                                ("both_clean_correct", applied[r] & correct[r] & correct[d])):
                entry[label].update(outcomes(clean[r], changed[r], labels, mask.to(device)))
    result = []
    for (k, site, pos), entry in stats.items():
        pool = dict(entry["pool"])
        pool["available_per_example"] = pool.get("available", 0) / pool["examples"]
        triple_pool = dict(entry["triple_pool"])
        triple_pool["available_per_example"] = triple_pool["available"] / triple_pool["examples"]
        result.append(dict(after_round=k, site=site, position=args.length if pos is None else pos, natural_training_pool=pool,
                           natural_three_endpoint_pool=triple_pool,
                           intermediate_readout=dict(entry["reads"]),
                           **{s: summarize_outcomes(entry[s]) for s in ("all_applied", "both_clean_correct")}))
    perturbation = dict(mode="semantic_swap", sites=sites, prefix_positions=positions if sites != ["eq"] else [],
                        after_rounds=boundaries, prefix_step=args.prefix_step, require_decoded=args.require_decoded,
                        apply_to="all_eligible", pair_seed=seed+args.length, pool_seed=seed+1, exchange_seed=seed+2)
    return dict(split=args.split, length=args.length, budget=budget, prefix_step=args.prefix_step,
                probe="three-endpoint", perturbation=perturbation,
                pool_cap=cap, constructed_pairs=dict(constructions), natural_pool_pairs=dict(pair_stats),
                require_decoded=args.require_decoded, training_pool_requires_decoded=training_requires_decoded,
                results=result)
