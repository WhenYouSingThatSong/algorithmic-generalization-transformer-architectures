"""Matched counterfactual interventions: identical graphs, steps, cells and wrong values for every group.

Test-time only (distinct from training corruption): one condition at a time, values guaranteed wrong,
two starts (teacher hint t, or the model's natural state at t), each with a clean counterpart; every run
continues free running to the final loop 3n-1.
"""
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from dfs_fields import COLOR_WHITE, NUM_COLORS, Phase
from dfs_looped_model import DfsLoopedModel, distributions_from_fields
from dfs_state import CORE_FIELDS, slice_teacher

from core.corruption import CORRUPTIBLE, NODE_CORRUPTIBLE, corrupt_state
from core.evaluation import iterate_rollout
from core.losses import compare, flatten_core
from core.semantics import all_true, check_final
from core.state import Batch, LoopState, decode, replace_rows

CONDITIONS: Dict[str, Tuple[str, ...]] = dict(
    color=('color',), parent=('pi_h',), stack_prev=('s_prev',), stack_top=('s_last',), discovery=('d',),
    finish=('f',), control=('u',), joint=('color', 'pi_h', 'd'))
STARTS: Tuple[str, ...] = ('natural', 'teacher')
GRAPH_LEVEL: Tuple[str, ...] = ('s_last', 'u')
HORIZONS: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
NODE_CORE: Tuple[str, ...] = ('pi_h', 's_prev', 'color', 'd', 'f')


# ---------------------------------------------------------------- plan (depends only on inputs/labels)

def candidate_mask(condition: str, trace: Dict[str, np.ndarray]) -> np.ndarray:
    """[T, n] cells eligible for the condition at each hint; graph-level conditions use the field's own node."""
    hints, node_count = trace['pi_h'].shape
    node = np.arange(node_count)[None]
    if condition in ('stack_top', 'control'):
        return trace[CONDITIONS[condition][0]][:, None] == node
    rules = dict(color=lambda: trace['color'] != COLOR_WHITE, parent=lambda: trace['pi_h'] != node,
                 stack_prev=lambda: trace['s_prev'] != node, discovery=lambda: trace['d'] > 0,
                 finish=lambda: trace['f'] > 0, joint=lambda: (trace['pi_h'] != node) & (trace['d'] > 0))
    return rules[condition]()


def draw_other(rng: np.random.Generator, size: int, correct: int) -> int:
    value = int(rng.integers(size - 1))
    return value + (value >= correct)


def wrong_value(rng: np.random.Generator, field: str, correct: int, node_count: int, time_now: int) -> int:
    if field == 'color':
        return draw_other(rng, NUM_COLORS, correct)
    if field in ('d', 'f'):
        return draw_other(rng, time_now + 1, correct)
    return draw_other(rng, node_count, correct)


def stack_depth(s_prev: np.ndarray, top: int) -> int:
    depth, node = 1, top
    while s_prev[node] != node and depth <= len(s_prev):
        node, depth = int(s_prev[node]), depth + 1
    return depth


def tree_depths(pi: np.ndarray) -> np.ndarray:
    depths = np.zeros(len(pi), dtype=np.int64)
    for node in range(len(pi)):
        current, depth = node, 0
        while pi[current] != current and depth <= len(pi):
            current, depth = int(pi[current]), depth + 1
        depths[node] = depth
    return depths


def pending_backtrack(phase: np.ndarray, step: int) -> int:
    count = 0
    while step + 1 + count < len(phase) and phase[step + 1 + count] == Phase.FINISH:
        count += 1
    return count


TRACE_KEYS: Tuple[str, ...] = ('pi_h', 's_prev', 'color', 'd', 'f', 's_last', 'u', 'time', 'phase')


def read_trace(data: Batch, graph: int) -> Dict[str, np.ndarray]:
    trace = {k: data[k][graph].numpy().astype(np.int64) for k in TRACE_KEYS}
    trace['depths'] = tree_depths(data['pi'][graph].numpy().astype(np.int64))
    return trace


def plan_one(rng: np.random.Generator, trace: Dict[str, np.ndarray], condition: str) -> Dict[str, Any]:
    hints, node_count = trace['pi_h'].shape
    mask = candidate_mask(condition, trace)
    steps = np.flatnonzero(mask[1:hints - 1].any(-1)) + 1
    step = int(steps[rng.integers(len(steps))])
    pool = np.flatnonzero(mask[step])
    node = int(pool[rng.integers(len(pool))])
    correct = lambda f: int(trace[f][step] if f in GRAPH_LEVEL else trace[f][step, node])
    values = {f: wrong_value(rng, f, correct(f), node_count, int(trace['time'][step])) for f in CONDITIONS[condition]}
    return dict(step=step, node=node, values=values, remaining=hints - 1 - step, phase=int(trace['phase'][step]),
                stack_depth=stack_depth(trace['s_prev'][step], int(trace['s_last'][step])),
                backtrack_after=pending_backtrack(trace['phase'], step), target_depth=int(trace['depths'][node]))


def branch_count(pi: np.ndarray) -> int:
    children = np.bincount(pi[pi != np.arange(len(pi))], minlength=len(pi))
    return int((children >= 2).sum())


def make_plan(data: Batch, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    graphs = len(data['A'])
    plan: Dict[str, Any] = dict(seed=seed, n=int(data['pi_h'].shape[2]), graphs=graphs, conditions=list(CONDITIONS),
                                starts=list(STARTS), horizons=list(HORIZONS),
                                branch_count=torch.tensor([branch_count(data['pi'][g].numpy()) for g in range(graphs)]))
    traces = [read_trace(data, g) for g in range(graphs)]
    for condition in CONDITIONS:
        rows = [plan_one(rng, traces[g], condition) for g in range(graphs)]
        entry = {k: torch.tensor([r[k] for r in rows]) for k in rows[0] if k != 'values'}
        entry['values'] = {f: torch.tensor([r['values'][f] for r in rows]) for f in CONDITIONS[condition]}
        plan[condition] = entry
    return plan


def slice_plan(plan: Dict[str, Any], condition: str, start: int, stop: int) -> Dict[str, Any]:
    entry = plan[condition]
    out = {k: v[start:stop] for k, v in entry.items() if k != 'values'}
    out['values'] = {f: v[start:stop] for f, v in entry['values'].items()}
    return out


# ---------------------------------------------------------------- intervention runs

def cell_index(field: str, node: torch.Tensor, node_count: int) -> torch.Tensor:
    """Position of a cell in core.losses.flatten_core (node fields first, then s, u, s_last, time)."""
    if field in NODE_CORE:
        return NODE_CORE.index(field) * node_count + node
    graph_fields = [k for k in CORE_FIELDS if k not in NODE_CORE]
    return torch.full_like(node, len(NODE_CORE) * node_count + graph_fields.index(field))


def target_cells(condition: str, entry: Dict[str, Any], node_count: int) -> torch.Tensor:
    return torch.stack([cell_index(f, entry['node'], node_count) for f in CONDITIONS[condition]], -1)


def injection_masks(condition: str, entry: Dict[str, Any], rows: torch.Tensor, node_count: int) -> Tuple[Dict, Dict]:
    graphs = len(rows)
    node_mask = F.one_hot(entry['node'], node_count).bool() & rows[:, None]
    masks, targets = {}, {}
    for name in CORRUPTIBLE:
        is_node = name in NODE_CORRUPTIBLE
        active = name in CONDITIONS[condition]
        empty = torch.zeros((graphs, node_count) if is_node else (graphs,), dtype=torch.bool, device=rows.device)
        masks[name] = (node_mask if is_node else rows.clone()) if active else empty
        value = entry['values'][name] if active else torch.zeros(graphs, dtype=torch.long, device=rows.device)
        targets[name] = value[:, None].expand(graphs, node_count) if is_node else value
    return masks, targets


def make_hook(batch: Batch, condition: str, entry: Dict[str, Any], start: str, inject: bool):
    node_count = int(batch['pos'].shape[1])

    def hook(step: int, state: LoopState) -> LoopState:
        rows = entry['step'] == step
        if not bool(rows.any()):
            return state
        if start == 'teacher':
            teacher = LoopState(distributions_from_fields(slice_teacher(batch, entry['step'])), state.hidden)
            state = replace_rows(state, teacher, rows)
        if inject:
            masks, targets = injection_masks(condition, entry, rows, node_count)
            state = corrupt_state(state, masks, targets)
        return state
    return hook


@torch.no_grad()
def run_correctness(model: DfsLoopedModel, batch: Batch, hook=None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Core-cell correctness [loops+1, B, 5n+4] versus teacher hint at each loop, and final semantic flags."""
    hints = int(batch['pi_h'].shape[1])
    rows: List[torch.Tensor] = []
    final: Dict[str, torch.Tensor] = {}
    for loop, state, _ in iterate_rollout(model, batch, hints - 1, hook):
        decoded = decode(state.fields)
        target = slice_teacher(batch, torch.full((len(batch['A']),), loop, dtype=torch.long, device=batch['A'].device))
        rows.append(flatten_core(compare(decoded, target)))
        if loop == hints - 1:
            final = dict(semantic=all_true(check_final(decoded.pi_h, decoded.d, decoded.f, decoded.color, batch['A'])))
    correctness = torch.stack(rows)
    final['exact'] = correctness[-1].all(-1)
    return correctness, final


def teacher_unchanged(batch: Batch, step: torch.Tensor) -> torch.Tensor:
    now = slice_teacher(batch, step)
    nxt = slice_teacher(batch, (step + 1).clamp_max(int(batch['pi_h'].shape[1]) - 1))
    return flatten_core({k: getattr(now, k) == getattr(nxt, k) for k in CORE_FIELDS})


def gather_loops(correctness: torch.Tensor, loops: torch.Tensor) -> torch.Tensor:
    """correctness [L+1, B, C], loops [B] -> [B, C]."""
    index = loops.view(1, -1, 1).expand(1, correctness.shape[1], correctness.shape[2])
    return correctness.gather(0, index).squeeze(0)


def recovery_times(target_ok: torch.Tensor, step: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """target_ok [L+1, B]; first k>=1 with the target correct, and first k from which it stays correct (-1 if none)."""
    total = target_ok.shape[0] - 1
    loop = torch.arange(total + 1, device=step.device)[:, None]
    after = loop > step[None]
    hit = target_ok & after
    first = torch.where(hit.any(0), hit.float().argmax(0) - step, torch.full_like(step, -1))
    wrong_after = (~target_ok) & after
    last_wrong = torch.where(wrong_after.any(0), total - wrong_after.flip(0).float().argmax(0), step)
    stable = torch.where(last_wrong < total, last_wrong + 1 - step, torch.full_like(step, -1))
    return first, stable


def transition_counts(correctness: torch.Tensor, step: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    loop = torch.arange(1, correctness.shape[0], device=step.device)[:, None, None]
    after = loop > step[None, :, None]
    previous, current = correctness[:-1], correctness[1:]
    c2i = ((previous & ~current) & after).sum((0, 2))
    i2c = ((~previous & current) & after).sum((0, 2))
    return c2i, i2c


def summarize_injection(clean: torch.Tensor, dirty: torch.Tensor, base_ok: torch.Tensor, cells: torch.Tensor,
                        step: torch.Tensor, unchanged: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Per-graph counts. base_ok [B, C]: correctness of the state being injected (before corruption)."""
    total = clean.shape[0] - 1
    is_target = torch.zeros_like(base_ok).scatter(1, cells, True)
    others_ok = base_ok & ~is_target
    target_ok = dirty.gather(2, cells[None].expand(dirty.shape[0], -1, -1)).all(-1)
    first, stable = recovery_times(target_ok, step)
    out: Dict[str, torch.Tensor] = dict(first_recovery=first, stable_recovery=stable)
    for horizon in tuple(HORIZONS) + ('end',):
        loops = torch.full_like(step, total) if horizon == 'end' else (step + horizon).clamp_max(total)
        d, c = gather_loops(dirty, loops), gather_loops(clean, loops)
        out[f'recovered_{horizon}'] = target_ok.gather(0, loops[None]).squeeze(0)
        out[f'retained_dirty_{horizon}'] = (others_ok & d).sum(-1)
        out[f'retained_clean_{horizon}'] = (others_ok & c).sum(-1)
        out[f'propagated_{horizon}'] = (~is_target & c & ~d).sum(-1)
        out[f'clean_ok_others_{horizon}'] = (~is_target & c).sum(-1)
        out[f'downstream_dirty_{horizon}'] = d.float().mean(-1)
        out[f'downstream_clean_{horizon}'] = c.float().mean(-1)
    first_loop = (step + 1).clamp_max(total)
    eligible_cells = others_ok & unchanged
    out['overcorrect_dirty'] = (eligible_cells & ~gather_loops(dirty, first_loop)).sum(-1)
    out['overcorrect_clean'] = (eligible_cells & ~gather_loops(clean, first_loop)).sum(-1)
    out['overcorrect_cells'] = eligible_cells.sum(-1)
    out['others_ok_at_injection'] = others_ok.sum(-1)
    out['c2i_dirty'], out['i2c_dirty'] = transition_counts(with_injected_row(dirty, step, base_ok & ~is_target), step)
    out['c2i_clean'], out['i2c_clean'] = transition_counts(with_injected_row(clean, step, base_ok), step)
    return out


def with_injected_row(correctness: torch.Tensor, step: torch.Tensor, injected_ok: torch.Tensor) -> torch.Tensor:
    """Loop t was recorded before the hook ran; transitions must start from the state actually fed to step t."""
    adjusted = correctness.clone()
    adjusted[step, torch.arange(len(step), device=step.device)] = injected_ok
    return adjusted


@torch.no_grad()
def recovery_batch(model: DfsLoopedModel, batch: Batch, plan: Dict[str, Any], start_index: int) -> List[Dict[str, np.ndarray]]:
    node_count = int(batch['pos'].shape[1])
    size = len(batch['A'])
    device = batch['A'].device
    natural, natural_final = run_correctness(model, batch)
    records: List[Dict[str, np.ndarray]] = []
    for condition in plan['conditions']:
        entry = {k: (v.to(device) if torch.is_tensor(v) else {f: x.to(device) for f, x in v.items()})
                 for k, v in slice_plan(plan, condition, start_index, start_index + size).items()}
        cells = target_cells(condition, entry, node_count)
        unchanged = teacher_unchanged(batch, entry['step'])
        for start in plan['starts']:
            if start == 'natural':
                clean, clean_final = natural, natural_final
                base_ok = gather_loops(natural, entry['step'])
            else:
                clean, clean_final = run_correctness(model, batch, make_hook(batch, condition, entry, start, False))
                base_ok = torch.ones_like(natural[0])
            dirty, dirty_final = run_correctness(model, batch, make_hook(batch, condition, entry, start, True))
            eligible = base_ok.gather(1, cells).all(-1)
            row = summarize_injection(clean, dirty, base_ok, cells, entry['step'], unchanged)
            row.update(eligible=eligible, final_exact_dirty=dirty_final['exact'], final_exact_clean=clean_final['exact'],
                       final_semantic_dirty=dirty_final['semantic'], final_semantic_clean=clean_final['semantic'],
                       graph=torch.arange(start_index, start_index + size, device=device),
                       branch_count=plan['branch_count'][start_index:start_index + size].to(device),
                       **{k: entry[k] for k in ('step', 'node', 'remaining', 'phase', 'stack_depth', 'backtrack_after', 'target_depth')})
            record = {k: v.cpu().numpy() for k, v in row.items()}
            record['condition'] = np.array([condition] * size)
            record['start'] = np.array([start] * size)
            records.append(record)
    return records


def concatenate(records: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    return {k: np.concatenate([r[k] for r in records]) for k in records[0]}


# ---------------------------------------------------------------- summaries

def pooled(table: Dict[str, np.ndarray], select: np.ndarray) -> Dict[str, Any]:
    div = lambda a, b: float(a) / float(b) if b else None
    e = select & table['eligible']
    out: Dict[str, Any] = dict(records=int(select.sum()), eligible=int(e.sum()))
    for horizon in tuple(HORIZONS) + ('end',):
        out[f'recovery_rate_{horizon}'] = div(table[f'recovered_{horizon}'][e].sum(), e.sum())
        out[f'retention_dirty_{horizon}'] = div(table[f'retained_dirty_{horizon}'][e].sum(), table['others_ok_at_injection'][e].sum())
        out[f'retention_clean_{horizon}'] = div(table[f'retained_clean_{horizon}'][e].sum(), table['others_ok_at_injection'][e].sum())
        out[f'error_propagation_{horizon}'] = div(table[f'propagated_{horizon}'][e].sum(), table[f'clean_ok_others_{horizon}'][e].sum())
        out[f'downstream_dirty_{horizon}'] = float(table[f'downstream_dirty_{horizon}'][e].mean()) if e.any() else None
        out[f'downstream_clean_{horizon}'] = float(table[f'downstream_clean_{horizon}'][e].mean()) if e.any() else None
    recovered = e & (table['first_recovery'] > 0)
    stable = e & (table['stable_recovery'] > 0)
    out.update(
        recovery_steps_mean=float(table['first_recovery'][recovered].mean()) if recovered.any() else None,
        stable_recovery_rate=div(stable.sum(), e.sum()),
        stable_recovery_steps_mean=float(table['stable_recovery'][stable].mean()) if stable.any() else None,
        overcorrection_dirty=div(table['overcorrect_dirty'][e].sum(), table['overcorrect_cells'][e].sum()),
        overcorrection_clean=div(table['overcorrect_clean'][e].sum(), table['overcorrect_cells'][e].sum()),
        final_exact_dirty=div(table['final_exact_dirty'][e].sum(), e.sum()),
        final_exact_clean=div(table['final_exact_clean'][e].sum(), e.sum()),
        final_semantic_dirty=div(table['final_semantic_dirty'][e].sum(), e.sum()),
        final_semantic_clean=div(table['final_semantic_clean'][e].sum(), e.sum()),
        c2i_dirty=int(table['c2i_dirty'][e].sum()), i2c_dirty=int(table['i2c_dirty'][e].sum()),
        c2i_clean=int(table['c2i_clean'][e].sum()), i2c_clean=int(table['i2c_clean'][e].sum()))
    return out


STRATA: Dict[str, Sequence[float]] = dict(
    remaining=(0, 8, 32, 128, 1e9), stack_depth=(0, 2, 8, 32, 1e9), backtrack_after=(0, 1, 2, 8, 1e9),
    target_depth=(0, 2, 8, 32, 1e9), branch_count=(0, 1, 2, 4, 1e9))
STRATUM_KEYS: Tuple[str, ...] = ('recovery_rate_1', 'recovery_rate_8', 'recovery_rate_end', 'error_propagation_8',
                                 'retention_dirty_8', 'final_semantic_dirty', 'eligible')


def stratify(table: Dict[str, np.ndarray], select: np.ndarray) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, edges in STRATA.items():
        bins = {}
        for low, high in zip(edges[:-1], edges[1:]):
            row = pooled(table, select & (table[key] >= low) & (table[key] < high))
            bins[f'[{low:g},{high:g})'] = {k: row[k] for k in STRATUM_KEYS}
        out[key] = bins
    out['phase'] = {Phase(p).name: {k: v for k, v in pooled(table, select & (table['phase'] == p)).items() if k in STRATUM_KEYS}
                    for p in sorted(set(table['phase'].tolist()))}
    return out


def summarize(table: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
    rows = []
    for start in STARTS:
        for condition in CONDITIONS:
            select = (table['start'] == start) & (table['condition'] == condition)
            if select.any():
                rows.append(dict(start=start, condition=condition, **pooled(table, select), strata=stratify(table, select)))
    return rows


def evaluate_recovery(model: DfsLoopedModel, batches: List[Batch], plan: Dict[str, Any]) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Any]]]:
    model.eval()
    records: List[Dict[str, np.ndarray]] = []
    offset = 0
    for batch in batches:
        records += recovery_batch(model, batch, plan, offset)
        offset += len(batch['A'])
    table = concatenate(records)
    return table, summarize(table)
