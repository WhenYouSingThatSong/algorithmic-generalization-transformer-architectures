"""The one training rollout shared by A/B/C/D; self_correction only toggles corruption."""
from collections import defaultdict
from typing import Any
import torch
import torch.nn.functional as F
from models.looped_bfs import Batch, LoopedBFS, State
from models.corruption import (BatchPlan, corrupt_state, corruption_statistics, step_mask, teacher)

ROLLOUT_MODES: tuple[str, ...] = ('free_running', 'teacher_forced')


def rollout_steps(b: Batch) -> int:
    return max(1, int(b['lengths'].max())-1)


def teacher_state(b: Batch, t: int, hidden: torch.Tensor) -> State:
    parent, reach = teacher(b, t)
    return F.one_hot(parent, b['s'].shape[-1]).float(), reach, hidden


def step_losses(pointer_logits: torch.Tensor, reach_logits: torch.Tensor, parent: torch.Tensor,
                reach: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    pointer = F.cross_entropy(pointer_logits.flatten(0, 1), parent.flatten(), reduction='none').view_as(parent)
    return pointer, F.binary_cross_entropy_with_logits(reach_logits, reach, reduction='none')


@torch.no_grad()
def recovery_record(pointer: torch.Tensor, reach_loss: torch.Tensor, pointer_logits: torch.Tensor,
                    reach_logits: torch.Tensor, parent: torch.Tensor, reach: torch.Tensor,
                    mask: torch.Tensor) -> dict[str, float]:
    recovered = (pointer_logits.argmax(-1) == parent) & ((reach_logits > 0) == (reach > .5))
    return dict(recovery_pointer_ce_sum=float(pointer[mask].sum()), recovery_reach_bce_sum=float(reach_loss[mask].sum()),
                unmasked_pointer_ce_sum=float(pointer[~mask].sum()), unmasked_reach_bce_sum=float(reach_loss[~mask].sum()),
                unmasked_nodes=int((~mask).sum()), one_step_recovered=int(recovered[mask].sum()))


def rollout_loss(model: LoopedBFS, b: Batch, plan: BatchPlan, config: dict[str, Any],
                 mode: str | None = None, operation: str = 'swap') -> tuple[torch.Tensor, dict[str, float]]:
    """mode defaults to the contract's rollout.mode; an explicit mode is only for historical equivalence tests."""
    mode = mode or config['rollout']['mode']
    if mode not in ROLLOUT_MODES:
        raise ValueError(f'unknown rollout mode {mode}')
    weights = config['loss']
    steps = rollout_steps(b)
    state = model.initial(b)
    total = 0.
    record: dict[str, float] = defaultdict(float)
    for t in range(steps):
        if mode == 'teacher_forced':
            state = teacher_state(b, t, state[2])
        mask = step_mask(b, plan, t, bool(config['self_correction']))
        if mask.any():
            target_parent = plan.pointer_target[t].to(mask.device)
            target_reach = plan.reach_target[t].to(mask.device)
            corrupted = corrupt_state(state, mask, target_parent, target_reach, operation)
            for key, value in corruption_statistics(b, t, state, corrupted, mask, target_parent, target_reach).items():
                record[key] += value
            state = corrupted
        pointer_logits, reach_logits, z = model.step(b, state)
        parent, reach = teacher(b, t+1)
        pointer, reach_loss = step_losses(pointer_logits, reach_logits, parent, reach)
        pointer_mean, reach_mean = pointer.mean(), reach_loss.mean()
        total = total + weights['pointer_ce_weight']*pointer_mean + weights['reach_bce_weight']*reach_mean
        record['pointer_ce'] += float(pointer_mean.detach())/steps
        record['reach_bce'] += float(reach_mean.detach())/steps
        if mask.any():
            for key, value in recovery_record(pointer, reach_loss, pointer_logits, reach_logits, parent, reach, mask).items():
                record[key] += value
        state = model.feedback(pointer_logits, reach_logits, z)
    loss = total/steps
    record['loss'] = float(loss.detach())
    record['corrupted_batch'] = float(record.get('masked_nodes', 0) > 0)
    record['steps'] = steps
    return loss, dict(record)
