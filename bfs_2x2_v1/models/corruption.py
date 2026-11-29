"""Shared corruption plan and the single corruption operator used by B and D (and by evaluation)."""
from dataclasses import dataclass
from typing import Any
import torch
import torch.nn.functional as F
from models.looped_bfs import Batch, State

OPERATIONS: tuple[str, ...] = ('swap', 'onehot')


@dataclass(frozen=True)
class CorruptionSchedule:
    batch_prob: float
    token_prob: float
    seed_offset: int

    @staticmethod
    def from_config(config: dict[str, Any]) -> 'CorruptionSchedule':
        c = config['corruption']
        return CorruptionSchedule(float(c['batch_prob']), float(c['token_prob']), int(c['plan_generator_seed_offset']))


@dataclass(frozen=True)
class BatchPlan:
    apply: bool
    token: torch.Tensor           # [steps, batch, n] bool
    pointer_target: torch.Tensor  # [steps, batch, n] long
    reach_target: torch.Tensor    # [steps, batch, n] long in {0, 1}


def plan_generator(seed: int, schedule: CorruptionSchedule) -> torch.Generator:
    return torch.Generator().manual_seed(seed+schedule.seed_offset)


def draw_batch_plan(generator: torch.Generator, steps: int, batch: int, n: int, schedule: CorruptionSchedule) -> BatchPlan:
    """Every tensor is drawn for every batch and group, so plan streams never depend on group or coin."""
    coin = torch.rand((), generator=generator) < schedule.batch_prob
    token = torch.rand((steps, batch, n), generator=generator) < schedule.token_prob
    pointer_target = torch.randint(n, (steps, batch, n), generator=generator)
    reach_target = torch.randint(2, (steps, batch, n), generator=generator)
    return BatchPlan(bool(coin), token, pointer_target, reach_target)


def empty_plan(steps: int, batch: int, n: int) -> BatchPlan:
    zeros = torch.zeros((steps, batch, n), dtype=torch.long)
    return BatchPlan(False, zeros.bool(), zeros, zeros)


def teacher(b: Batch, t: int) -> tuple[torch.Tensor, torch.Tensor]:
    index = torch.arange(b['s'].shape[0], device=b['s'].device)
    t_clamped = torch.minimum(torch.full_like(b['lengths'], t), b['lengths']-1)
    return b['pi'][t_clamped, index], b['reach'][t_clamped, index]


def candidates(b: Batch, t: int) -> torch.Tensor:
    """Paper 'last' strategy for BFS: nodes newly reached in teacher hint t."""
    _, now = teacher(b, t)
    previous = torch.zeros_like(now) if t == 0 else teacher(b, t-1)[1]
    return (now > .5) & (previous < .5)


def step_mask(b: Batch, plan: BatchPlan, t: int, self_correction: bool) -> torch.Tensor:
    if not (self_correction and plan.apply):
        return torch.zeros_like(b['s'], dtype=torch.bool)
    return candidates(b, t) & plan.token[t].to(b['s'].device)


def swap_rows(parent: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Exchange the probability of the current argmax and the target; row values are only permuted."""
    current = parent.argmax(-1, keepdim=True)
    target = target.unsqueeze(-1)
    current_value, target_value = parent.gather(-1, current), parent.gather(-1, target)
    return parent.scatter(-1, current, target_value).scatter(-1, target, current_value)


def corrupt_state(state: State, mask: torch.Tensor, pointer_target: torch.Tensor, reach_target: torch.Tensor,
                  operation: str = 'swap') -> State:
    if operation not in OPERATIONS:
        raise ValueError(f'unknown corruption operation {operation}')
    parent, reach, hidden = state
    if operation == 'swap':
        new_parent = swap_rows(parent, pointer_target)
        flip = reach_target.bool() != (reach > .5)
        new_reach = torch.where(flip, 1-reach, reach)
    else:
        new_parent = F.one_hot(pointer_target, parent.shape[-1]).to(parent.dtype)
        new_reach = reach_target.to(reach.dtype)
    parent = torch.where(mask[..., None], new_parent.detach(), parent)
    reach = torch.where(mask, new_reach.detach(), reach)
    return parent, reach, hidden


@torch.no_grad()
def corruption_statistics(b: Batch, t: int, before: State, after: State, mask: torch.Tensor,
                          pointer_target: torch.Tensor, reach_target: torch.Tensor) -> dict[str, int]:
    teacher_parent, teacher_reach = teacher(b, t)
    parent_before, reach_before = before[0].argmax(-1), before[1] > .5
    parent_after, reach_after = after[0].argmax(-1), after[1] > .5
    target_reach = reach_target.bool()
    count = lambda x: int((x & mask).sum())
    return dict(
        masked_nodes=int(mask.sum()),
        parent_error_vs_teacher=count(pointer_target != teacher_parent),
        reach_error_vs_teacher=count(target_reach != (teacher_reach > .5)),
        any_error_vs_teacher=count((pointer_target != teacher_parent) | (target_reach != (teacher_reach > .5))),
        parent_changed_vs_model=count(parent_after != parent_before),
        reach_changed_vs_model=count(reach_after != reach_before),
        decoded_equals_target=count((parent_after == pointer_target) & (reach_after == target_reach)),
        unmasked_changed=int((((parent_after != parent_before) | (reach_after != reach_before)) & ~mask).sum()))
