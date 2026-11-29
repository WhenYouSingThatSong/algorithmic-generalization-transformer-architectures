"""The one training rollout shared by A/B/C/D: free running from CLRS hint 0 for 3n-1 steps with full BPTT.

self_correction only toggles corruption of the state entering a step; the target is always teacher hint t+1.
"""
from collections import defaultdict
from typing import Any, Dict, Optional, Tuple

import torch

from dfs_looped_model import DfsLoopedModel, prepare_graph
from dfs_state import ALL_FIELDS, FieldState, decode_fields

from core.corruption import BatchPlan, Masks, corrupt_state, corruption_statistics, map_targets, step_masks
from core.losses import cell_losses, compare, field_means, tick_divisor, weighted_step_loss
from core.state import Batch, LoopState, detach_state, encode, feedback, initial_state, teacher_fields


def rollout_steps(batch: Batch) -> int:
    """3n-1 transitions; data.take guarantees one constant length per batch."""
    return int(batch['pi_h'].shape[1]) - 1


@torch.no_grad()
def recovery_record(masks: Masks, cells: Dict[str, torch.Tensor], correct: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """Next-step loss and one-step recovery on corrupted cells; a logged subset of the same loss."""
    record: Dict[str, float] = defaultdict(float)
    for name, mask in masks.items():
        record['recovery_loss_sum'] += float(cells[name][mask].sum())
        record['one_step_recovered'] += int(correct[name][mask].sum())
        record['unmasked_loss_sum'] += float(cells[name][~mask].sum())
        record['unmasked_cells'] += int((~mask).sum())
    return dict(record)


def apply_corruption(batch: Batch, plan: BatchPlan, step: int, state: LoopState, self_correction: bool,
                     record: Dict[str, float]) -> Tuple[LoopState, Optional[Masks]]:
    masks = step_masks(batch, plan, step, self_correction)
    if masks is None:
        return state, None
    targets = map_targets(batch, plan, step)
    corrupted = corrupt_state(state, masks, targets)
    for key, value in corruption_statistics(batch, step, state, corrupted, masks, targets).items():
        record[key] += value
    return corrupted, masks


def accumulate_step(record: Dict[str, float], means: Dict[str, torch.Tensor], steps: int) -> None:
    for name in ALL_FIELDS:
        record[f'loss_{name}'] += float(means[name].detach()) / steps


def rollout_loss(model: DfsLoopedModel, batch: Batch, plan: BatchPlan,
                 config: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, float]]:
    weights: Dict[str, float] = config['loss']['field_weights']
    self_correction: bool = bool(config['self_correction'])
    steps: int = rollout_steps(batch)
    divisor: float = tick_divisor(config['loss'], int(batch['pos'].shape[1]))
    window: Any = config['rollout'].get('bptt_window', 'none')
    graph: Batch = prepare_graph(batch['A'], batch['pos'])
    state: LoopState = initial_state(model, batch)
    total: torch.Tensor = torch.zeros((), device=batch['pos'].device)
    record: Dict[str, float] = defaultdict(float)
    for step in range(steps):
        state, masks = apply_corruption(batch, plan, step, state, self_correction, record)
        logits, latent = model.step(encode(model, state, graph), graph)
        target: FieldState = teacher_fields(batch, step + 1)
        cells = cell_losses(logits, target, divisor)
        means = field_means(cells)
        total = total + weighted_step_loss(means, weights)
        accumulate_step(record, means, steps)
        if masks is not None:
            correct = compare(decode_fields(logits), target)
            for key, value in recovery_record(masks, cells, correct).items():
                record[key] += value
        state = feedback(model, logits, latent)
        if window != 'none' and (step + 1) % int(window) == 0:
            state = detach_state(state)
    loss: torch.Tensor = total / steps
    record['loss'] = float(loss.detach())
    record['corrupted_batch'] = float(record.get('masked_cells', 0) > 0)
    record['steps'] = steps
    return loss, dict(record)
