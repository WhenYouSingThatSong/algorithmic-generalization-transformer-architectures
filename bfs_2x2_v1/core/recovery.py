"""Matched recovery evaluation: identical graphs, nodes, loop, corruption type and target for every group."""
from collections import defaultdict
from typing import Any
import torch
import torch.nn.functional as F
from core.semantics import distances, node_validity
from models.corruption import corrupt_state
from models.looped_bfs import Batch, LoopedBFS, State, decode

CONDITIONS: tuple[str, ...] = ('parent', 'reach', 'both')
STARTS: tuple[str, ...] = ('natural', 'teacher')


def make_plan(data: Batch, seed: int, post_loops: int = 8) -> dict[str, Any]:
    """One target node per graph: uniform among depth>=2 nodes, else depth 1. Depends only on inputs/labels."""
    generator = torch.Generator().manual_seed(seed)
    dist = distances(data['adj'], data['s'])
    targets, depths = [], []
    for graph in range(len(dist)):
        pool = torch.nonzero(dist[graph] >= 2).flatten()
        if not len(pool):
            pool = torch.nonzero(dist[graph] == 1).flatten()
        choice = pool[torch.randint(len(pool), (1,), generator=generator)].item()
        targets.append(choice)
        depths.append(int(dist[graph, choice]))
    injection_loop = int(data['lengths'].max())  # max valid transitions + 1, the depth budget
    return dict(seed=seed, target=torch.tensor(targets), target_depth=torch.tensor(depths),
                injection_loop=injection_loop, post_loops=post_loops,
                conditions=list(CONDITIONS), starts=list(STARTS),
                parent_target='self_pointer (always invalid because depth>0)', reach_target=0)


@torch.no_grad()
def advance(model: LoopedBFS, b: Batch, state: State, loops: int, static_off: bool = False) -> list[State]:
    states = [state]
    for _ in range(loops):
        pointer_logits, reach_logits, z = model.step(b, states[-1], static_off=static_off)
        states.append(model.feedback(pointer_logits, reach_logits, z))
    return states


def injection(b: Batch, base: State, target: torch.Tensor, condition: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = b['s'].shape[-1]
    mask = F.one_hot(target, n).bool()
    parent_now, reach_now = decode(base)
    pointer_target = torch.where(mask, torch.arange(n, device=mask.device)[None], parent_now) if condition != 'reach' else parent_now
    reach_target = torch.zeros_like(reach_now, dtype=torch.long) if condition != 'parent' else reach_now.long()
    return mask, pointer_target, reach_target


@torch.no_grad()
def recovery_batch(model: LoopedBFS, b: Batch, target: torch.Tensor, plan: dict[str, Any], condition: str,
                   start: str, operation: str, static_off: bool) -> dict[int, dict[str, int]]:
    dist = distances(b['adj'], b['s'])
    natural = advance(model, b, model.initial(b), plan['injection_loop'])[-1]
    if start == 'teacher':
        base = (F.one_hot(b['out'], b['s'].shape[-1]).float(), b['final_reach'].clone(), natural[2])
    else:
        base = natural
    mask, pointer_target, reach_target = injection(b, base, target, condition)
    corrupted = corrupt_state(base, mask, pointer_target, reach_target, operation)
    validity = lambda s: node_validity(*decode(s), b['adj'], dist)
    valid_base, valid_injected = validity(base), validity(corrupted)
    eligible = (valid_base & ~valid_injected & mask).any(-1)
    children = (b['out'] == target[:, None]) & ~mask & (dist > 0)
    others = ~mask & valid_base
    clean_run = advance(model, b, base, plan['post_loops'], static_off)
    dirty_run = advance(model, b, corrupted, plan['post_loops'], static_off)
    rows: dict[int, dict[str, int]] = {}
    for k, (clean, dirty) in enumerate(zip(clean_run, dirty_run)):
        valid_clean, valid_dirty = validity(clean), validity(dirty)
        target_dirty = (valid_dirty & mask).any(-1)
        target_clean = (valid_clean & mask).any(-1)
        child_ok = children & valid_clean
        rows[k] = dict(graphs=len(target), eligible=int(eligible.sum()),
                       target_recovered=int((target_dirty & eligible).sum()), target_clean_valid=int((target_clean & eligible).sum()),
                       other_valid_at_injection=int(others.sum()), other_retained_dirty=int((others & valid_dirty).sum()),
                       other_retained_clean=int((others & valid_clean).sum()),
                       children_valid_clean=int(child_ok.sum()), children_broken_dirty=int((child_ok & ~valid_dirty).sum()),
                       fs_dirty=int(valid_dirty.all(-1).sum()), fs_clean=int(valid_clean.all(-1).sum()),
                       fs_dirty_eligible=int((valid_dirty.all(-1) & eligible).sum()))
    return rows


def summarize_rows(totals: dict[int, dict[str, int]]) -> list[dict[str, Any]]:
    div = lambda a, b: a/b if b else None
    out = []
    for k in sorted(totals):
        c = totals[k]
        out.append(dict(post_loop=k, **c,
                        recovery_rate=div(c['target_recovered'], c['eligible']),
                        clean_target_rate=div(c['target_clean_valid'], c['eligible']),
                        retention_dirty=div(c['other_retained_dirty'], c['other_valid_at_injection']),
                        retention_clean=div(c['other_retained_clean'], c['other_valid_at_injection']),
                        regression_dirty=div(c['other_valid_at_injection']-c['other_retained_dirty'], c['other_valid_at_injection']),
                        child_propagation=div(c['children_broken_dirty'], c['children_valid_clean']),
                        fs_dirty_rate=div(c['fs_dirty'], c['graphs']), fs_clean_rate=div(c['fs_clean'], c['graphs']),
                        fs_dirty_eligible_rate=div(c['fs_dirty_eligible'], c['eligible'])))
    return out


@torch.no_grad()
def evaluate_recovery(model: LoopedBFS, batches: list[Batch], plan: dict[str, Any], operation: str,
                      static_off_options: tuple[bool, ...] = (False, True)) -> list[dict[str, Any]]:
    model.eval()
    results = []
    for start in plan['starts']:
        for condition in plan['conditions']:
            for static_off in static_off_options:
                totals: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
                offset = 0
                for b in batches:
                    target = plan['target'][offset:offset+len(b['s'])].to(b['s'].device)
                    offset += len(b['s'])
                    for k, row in recovery_batch(model, b, target, plan, condition, start, operation, static_off).items():
                        for key, value in row.items():
                            totals[k][key] += value
                results.append(dict(start=start, condition=condition, static_off=static_off, operation=operation,
                                    curve=summarize_rows({k: dict(v) for k, v in totals.items()})))
    return results
