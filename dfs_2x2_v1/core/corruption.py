"""Shared corruption plan and the single corruption operator used by B and D (and by evaluation).

The plan is drawn for every batch and every group from a dedicated generator, so plan streams never
depend on group or coin. Candidates are cells written in teacher hint t (paper `last` strategy); the
operator acts on the model's own state entering step t, so corrupted values persist in free running.
"""
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch

from dfs_looped_model import StateDistributions
from dfs_state import NUM_COLORS, FieldState

from core.state import Batch, LoopState, decode, teacher_fields

NODE_CORRUPTIBLE: Tuple[str, ...] = ('pi_h', 's_prev', 'color', 'd', 'f')
GRAPH_CORRUPTIBLE: Tuple[str, ...] = ('s', 'u', 's_last', 'time')
CORRUPTIBLE: Tuple[str, ...] = NODE_CORRUPTIBLE + GRAPH_CORRUPTIBLE
ERROR_FAMILY: Dict[str, str] = dict(pi_h='parent', s_prev='stack', s_last='stack', color='visit', d='timestamp',
                                    f='timestamp', time='timestamp', u='control', s='control')
POINTER_LIKE: Tuple[str, ...] = ('pi_h', 's_prev', 's', 'u', 's_last')
MASK_FIELDS: Tuple[str, ...] = ('s', 'u', 's_last')
Masks = Dict[str, torch.Tensor]


@dataclass(frozen=True)
class CorruptionSchedule:
    batch_prob: float
    token_prob: float
    seed_offset: int

    @staticmethod
    def from_config(config: Dict[str, Any]) -> 'CorruptionSchedule':
        c = config['corruption']
        return CorruptionSchedule(float(c['batch_prob']), float(c['token_prob']), int(c['plan_generator_seed_offset']))


@dataclass(frozen=True)
class BatchPlan:
    apply: bool
    token: Masks     # field -> [steps, batch, n] (node) or [steps, batch] (graph), bool
    uniform: Dict[str, torch.Tensor]  # same shapes, U(0,1) mapped to each field's domain at use time


def plan_generator(seed: int, schedule: CorruptionSchedule) -> torch.Generator:
    return torch.Generator().manual_seed(seed + schedule.seed_offset)


def cell_shape(name: str, steps: int, batch: int, node_count: int) -> Tuple[int, ...]:
    return (steps, batch, node_count) if name in NODE_CORRUPTIBLE else (steps, batch)


def draw_batch_plan(generator: torch.Generator, steps: int, batch: int, node_count: int,
                    schedule: CorruptionSchedule, force_apply: bool = False) -> BatchPlan:
    """Every tensor is drawn for every batch and group in a fixed field order."""
    coin: bool = bool(torch.rand((), generator=generator) < schedule.batch_prob)
    token: Masks = {}
    uniform: Dict[str, torch.Tensor] = {}
    for name in CORRUPTIBLE:
        shape = cell_shape(name, steps, batch, node_count)
        token[name] = torch.rand(shape, generator=generator) < schedule.token_prob
        uniform[name] = torch.rand(shape, generator=generator)
    return BatchPlan(coin or force_apply, token, uniform)


def empty_plan(steps: int, batch: int, node_count: int) -> BatchPlan:
    token = {k: torch.zeros(cell_shape(k, steps, batch, node_count), dtype=torch.bool) for k in CORRUPTIBLE}
    return BatchPlan(False, token, {k: v.float() for k, v in token.items()})


def candidates(batch: Batch, step: int) -> Masks:
    now: FieldState = teacher_fields(batch, step)
    if step == 0:
        return {k: torch.zeros_like(getattr(now, k), dtype=torch.bool) for k in CORRUPTIBLE}
    previous: FieldState = teacher_fields(batch, step - 1)
    return {k: getattr(now, k) != getattr(previous, k) for k in CORRUPTIBLE}


def step_masks(batch: Batch, plan: BatchPlan, step: int, self_correction: bool) -> Optional[Masks]:
    if not (self_correction and plan.apply):
        return None
    masks: Masks = {k: v & plan.token[k][step].to(v.device) for k, v in candidates(batch, step).items()}
    return masks if any(bool(m.any()) for m in masks.values()) else None


def map_targets(batch: Batch, plan: BatchPlan, step: int) -> Dict[str, torch.Tensor]:
    node_count: int = batch['pos'].shape[1]
    device: torch.device = batch['pos'].device
    time_now: torch.Tensor = teacher_fields(batch, step).time
    uniform = {k: v[step].to(device) for k, v in plan.uniform.items()}
    targets = {k: (uniform[k] * node_count).long().clamp_max(node_count - 1) for k in POINTER_LIKE}
    targets['color'] = (uniform['color'] * NUM_COLORS).long().clamp_max(NUM_COLORS - 1)
    for name in ('d', 'f'):
        targets[name] = torch.floor(uniform[name] * (time_now[:, None] + 1)).clamp_max(time_now[:, None])
    targets['time'] = torch.floor(uniform['time'] * (2 * node_count + 1)).clamp_max(2 * node_count)
    return targets


def swap_argmax(probabilities: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Exchange the probability of the current argmax and the target; values are only permuted."""
    current = probabilities.argmax(-1, keepdim=True)
    target = target.unsqueeze(-1)
    current_value, target_value = probabilities.gather(-1, current), probabilities.gather(-1, target)
    return probabilities.scatter(-1, current, target_value).scatter(-1, target, current_value)


def shift_scalar(value: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Moves the decoded value to `target` and keeps the fractional residual of a continuous value."""
    return value + (target.to(value.dtype) - value.detach().round().clamp_min(0))


def mix(mask: torch.Tensor, new: torch.Tensor, old: torch.Tensor) -> torch.Tensor:
    expanded = mask.reshape(*mask.shape, *([1] * (old.dim() - mask.dim())))
    return torch.where(expanded, new.detach(), old)


def corrupt_fields(fields: StateDistributions, masks: Masks, targets: Dict[str, torch.Tensor]) -> StateDistributions:
    pointers = dict(fields.pointers)
    for name in ('pi_h', 's_prev'):
        pointers[name] = mix(masks[name], swap_argmax(fields.pointers[name], targets[name]), fields.pointers[name])
    mask_dist = dict(fields.masks)
    for name in MASK_FIELDS:
        mask_dist[name] = mix(masks[name], swap_argmax(fields.masks[name], targets[name]), fields.masks[name])
    ticks = {k: mix(masks[k], shift_scalar(v, targets[k]), v) for k, v in fields.ticks.items()}
    return StateDistributions(pointers=pointers, color=mix(masks['color'], swap_argmax(fields.color, targets['color']), fields.color),
                              masks=mask_dist, ticks=ticks, time=mix(masks['time'], shift_scalar(fields.time, targets['time']), fields.time))


def corrupt_state(state: LoopState, masks: Masks, targets: Dict[str, torch.Tensor]) -> LoopState:
    """Hidden is left untouched, as in BFS 2x2."""
    return LoopState(corrupt_fields(state.fields, masks, targets), state.hidden)


@torch.no_grad()
def corruption_statistics(batch: Batch, step: int, before: LoopState, after: LoopState, masks: Masks,
                          targets: Dict[str, torch.Tensor]) -> Dict[str, int]:
    teacher: FieldState = teacher_fields(batch, step)
    decoded_before, decoded_after = decode(before.fields), decode(after.fields)
    stats: Dict[str, int] = dict(masked_cells=0, error_vs_teacher=0, changed_vs_model=0, decoded_equals_target=0,
                                 unmasked_changed=0)
    for name in CORRUPTIBLE:
        mask = masks[name]
        target, now = targets[name].to(getattr(teacher, name).dtype), getattr(teacher, name)
        changed = getattr(decoded_after, name) != getattr(decoded_before, name)
        family = ERROR_FAMILY[name]
        stats['masked_cells'] += int(mask.sum())
        stats['error_vs_teacher'] += int((mask & (target != now)).sum())
        stats[f'error_vs_teacher_{family}'] = stats.get(f'error_vs_teacher_{family}', 0) + int((mask & (target != now)).sum())
        stats['changed_vs_model'] += int((mask & changed).sum())
        stats['decoded_equals_target'] += int((mask & (getattr(decoded_after, name) == target)).sum())
        stats['unmasked_changed'] += int((~mask & changed).sum())
    return stats
