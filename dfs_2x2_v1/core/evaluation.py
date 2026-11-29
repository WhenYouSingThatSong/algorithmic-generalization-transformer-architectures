"""Free-running evaluation from CLRS hint 0 (Loop 0); exact, semantic and transition metrics in one pass.

The main budget is 3n-1 loops, fixed by n. Extra loops are diagnostics whose reference is the final hint.
"""
from collections import defaultdict
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch

from dfs_looped_model import DfsLoopedModel, prepare_graph
from dfs_state import ALL_FIELDS, FieldLogits, FieldState

from core.losses import cell_losses, compare, core_exact_rows, field_means, flatten_core, tick_divisor, weighted_step_loss
from core.semantics import FINAL_CHECKS, INTERMEDIATE_PREDICATES, all_true, check_final, check_intermediate, parent_only_legal
from core.state import Batch, LoopState, decode, encode, feedback, initial_state, teacher_fields

Hook = Callable[[int, LoopState], LoopState]


def iterate_rollout(model: DfsLoopedModel, batch: Batch, loops: int,
                    hook: Optional[Hook] = None) -> Iterator[Tuple[int, LoopState, Optional[FieldLogits]]]:
    """Yields (loop, state, logits); loop 0 is hint 0. `hook(step, state)` may edit the state entering a step."""
    graph: Batch = prepare_graph(batch['A'], batch['pos'])
    state: LoopState = initial_state(model, batch)
    yield 0, state, None
    for loop in range(1, loops + 1):
        if hook is not None:
            state = hook(loop - 1, state)
        logits, latent = model.step(encode(model, state, graph), graph)
        state = feedback(model, logits, latent)
        yield loop, state, logits


def reference_step(loop: int, hints: int) -> int:
    return min(loop, hints - 1)


def resolve_extra(extra_loops: Sequence[Any], node_count: int) -> List[int]:
    return sorted({node_count if e == 'n' else int(e) for e in extra_loops})


class StepCurve:
    """Per-loop sums over graphs/cells for loops 1..3n-1."""

    def __init__(self) -> None:
        self.sums: Dict[int, Dict[str, float]] = defaultdict(lambda: defaultdict(float))

    def add(self, loop: int, key: str, value: float) -> None:
        self.sums[loop][key] += value

    def rows(self) -> List[Dict[str, Any]]:
        out = []
        for loop in sorted(self.sums):
            c = self.sums[loop]
            row: Dict[str, Any] = dict(loop=loop, graphs=int(c['graphs']))
            row.update({f'acc_{k}': c[f'hit_{k}'] / c[f'cells_{k}'] for k in ALL_FIELDS})
            row.update(core_exact=c['core_exact'] / c['graphs'], intermediate_valid=c['valid'] / c['graphs'],
                       correct_to_incorrect=c['c2i'] / c['was_correct'] if c['was_correct'] else None,
                       incorrect_to_correct=c['i2c'] / c['was_incorrect'] if c['was_incorrect'] else None,
                       c2i=int(c['c2i']), i2c=int(c['i2c']))
            row.update({f'valid_{k}': c[f'valid_{k}'] / c['graphs'] for k in INTERMEDIATE_PREDICATES})
            out.append(row)
        return out


def add_step(curve: StepCurve, loop: int, correct: Dict[str, torch.Tensor], valid: Dict[str, torch.Tensor],
             previous_core: torch.Tensor, current_core: torch.Tensor) -> None:
    curve.add(loop, 'graphs', len(current_core))
    for name in ALL_FIELDS:
        curve.add(loop, f'hit_{name}', float(correct[name].sum()))
        curve.add(loop, f'cells_{name}', correct[name].numel())
    curve.add(loop, 'core_exact', float(core_exact_rows(correct).sum()))
    curve.add(loop, 'valid', float(all_true(valid).sum()))
    for name, value in valid.items():
        curve.add(loop, f'valid_{name}', float(value.sum()))
    curve.add(loop, 'c2i', float((previous_core & ~current_core).sum()))
    curve.add(loop, 'i2c', float((~previous_core & current_core).sum()))
    curve.add(loop, 'was_correct', float(previous_core.sum()))
    curve.add(loop, 'was_incorrect', float((~previous_core).sum()))


def final_record(decoded: FieldState, correct: Dict[str, torch.Tensor], batch: Batch, with_parent_only: bool) -> Dict[str, torch.Tensor]:
    checks = check_final(decoded.pi_h, decoded.d, decoded.f, decoded.color, batch['A'])
    record = dict(core_exact=core_exact_rows(correct), pi_exact=(decoded.pi_h == batch['pi']).all(-1),
                  semantic_fs=all_true(checks), **{f'check_{k}': v for k, v in checks.items()})
    if with_parent_only:
        record['parent_only_legal'] = parent_only_legal(decoded.pi_h, batch['A'])
    return record


@torch.no_grad()
def evaluate_batch(model: DfsLoopedModel, batch: Batch, weights: Dict[str, float], curve: StepCurve,
                   extra_loops: List[int], with_parent_only: bool, divisor: float = 1.) -> Dict[str, Any]:
    hints: int = int(batch['pi_h'].shape[1])
    main_loops: int = hints - 1
    totals: Dict[str, float] = defaultdict(float)
    finals: Dict[str, torch.Tensor] = {}
    trajectory_exact = torch.ones(len(batch['A']), dtype=torch.bool, device=batch['A'].device)
    semantic_trajectory = trajectory_exact.clone()
    previous_core = flatten_core(compare(decode(initial_state(model, batch).fields), teacher_fields(batch, 0)))
    for loop, state, logits in iterate_rollout(model, batch, main_loops + max(extra_loops, default=0)):
        if loop == 0:
            continue
        target = teacher_fields(batch, reference_step(loop, hints))
        decoded = decode(state.fields)
        correct = compare(decoded, target)
        if loop <= main_loops:
            means = field_means(cell_losses(logits, target, divisor))
            totals['loss'] += float(weighted_step_loss(means, weights)) / main_loops
            for name in ALL_FIELDS:
                totals[f'loss_{name}'] += float(means[name]) / main_loops
            valid = check_intermediate(decoded, batch['A'])
            current_core = flatten_core(correct)
            add_step(curve, loop, correct, valid, previous_core, current_core)
            previous_core = current_core
            trajectory_exact &= core_exact_rows(correct)
            semantic_trajectory &= all_true(valid)
        if loop == main_loops:
            finals.update(final_record(decoded, correct, batch, with_parent_only))
            finals.update({f'final_acc_{k}': correct[k].reshape(len(batch['A']), -1).float().mean(-1) for k in ALL_FIELDS})
        if loop - main_loops in extra_loops:
            extra = final_record(decoded, correct, batch, False)
            finals.update({f'extra{loop - main_loops}_{k}': extra[k] for k in ('core_exact', 'semantic_fs')})
    finals.update(trajectory_exact=trajectory_exact, semantic_trajectory=semantic_trajectory)
    return dict(totals=dict(totals), finals=finals)


@torch.no_grad()
def evaluate_free_rollout(model: DfsLoopedModel, batches: List[Batch], config: Dict[str, Any],
                          extra_loops: Sequence[Any] = (), with_parent_only: bool = False) -> Dict[str, Any]:
    model.eval()
    weights: Dict[str, float] = config['loss']['field_weights']
    node_count: int = int(batches[0]['pos'].shape[1])
    extra: List[int] = resolve_extra(extra_loops, node_count)
    divisor: float = tick_divisor(config['loss'], node_count)
    curve = StepCurve()
    loss_sums: Dict[str, float] = defaultdict(float)
    final_sums: Dict[str, float] = defaultdict(float)
    graphs: int = 0
    for batch in batches:
        result = evaluate_batch(model, batch, weights, curve, extra, with_parent_only, divisor)
        size = len(batch['A'])
        graphs += size
        for key, value in result['totals'].items():
            loss_sums[key] += value * size
        for key, value in result['finals'].items():
            final_sums[key] += float(value.float().sum())
    summary: Dict[str, Any] = dict(n=node_count, graphs=graphs, loops=int(batches[0]['pi_h'].shape[1]) - 1,
                                   extra_loops=extra, uses_oracle_length=False)
    summary.update({k: v / graphs for k, v in loss_sums.items()})
    summary.update({k: v / graphs for k, v in final_sums.items()})
    summary['exact_minus_semantic_gap'] = summary['semantic_fs'] - summary['core_exact']
    return dict(summary=summary, curve=curve.rows())


def validate(model: DfsLoopedModel, batches: List[Batch], config: Dict[str, Any]) -> Dict[str, Any]:
    summary = evaluate_free_rollout(model, batches, config)['summary']
    keys = ('n', 'graphs', 'loops', 'loss', 'core_exact', 'semantic_fs', 'pi_exact', 'trajectory_exact',
            'semantic_trajectory') + tuple(f'loss_{k}' for k in ALL_FIELDS) + tuple(f'check_{k}' for k in FINAL_CHECKS)
    out = {k: summary[k] for k in keys}
    out['final_state_exact'] = out.pop('core_exact')
    return out
