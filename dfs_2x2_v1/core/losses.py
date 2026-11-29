"""Cell-level DFS losses. Field loss = mean over its cells; step loss = weighted sum over the 10 fields.

Node fields give [B, n] cells, graph fields (s, u, v, s_last, time) give [B] cells. Averaging the cells of
a field over a row reproduces dfs_state.compute_field_losses exactly.
"""
from typing import Any, Dict

import torch
import torch.nn.functional as F

from dfs_state import ALL_FIELDS, CORE_FIELDS, MASK_ONE_FIELDS, POINTER_FIELDS, TICK_FIELDS, FieldLogits, FieldState

NODE_FIELDS: tuple = POINTER_FIELDS + ('color',) + TICK_FIELDS
GRAPH_FIELDS: tuple = MASK_ONE_FIELDS + ('time',)
TICK_LOSS_MODES: tuple = ('mse_in_tick_units', 'mse_over_2n_squared')


def tick_divisor(loss_config: Dict[str, Any], node_count: int) -> float:
    """d, f and time share one scale; 2n is the largest tick a graph of n nodes can reach."""
    mode: str = loss_config['ticks']
    if mode not in TICK_LOSS_MODES or loss_config['time'] != mode:
        raise ValueError(f'ticks and time must share one mode from {TICK_LOSS_MODES}, got {mode}/{loss_config["time"]}')
    return 1. if mode == 'mse_in_tick_units' else float(2 * node_count)


def cell_losses(logits: FieldLogits, target: FieldState, divisor: float = 1.) -> Dict[str, torch.Tensor]:
    losses: Dict[str, torch.Tensor] = {}
    for name, value in logits.pointers.items():
        losses[name] = F.cross_entropy(value.transpose(1, 2), getattr(target, name), reduction='none')
    losses['color'] = F.cross_entropy(logits.color.transpose(1, 2), target.color, reduction='none')
    for name, value in logits.ticks.items():
        losses[name] = ((value - getattr(target, name)) / divisor).square()
    for name, value in logits.mask_one.items():
        losses[name] = F.cross_entropy(value, getattr(target, name), reduction='none')
    losses['time'] = ((logits.time - target.time) / divisor).square()
    return losses


def field_means(cells: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Mean over nodes and graphs for each field (the BFS 2x2 reduction within one step)."""
    return {k: v.mean() for k, v in cells.items()}


def weighted_step_loss(means: Dict[str, torch.Tensor], weights: Dict[str, float]) -> torch.Tensor:
    return sum(float(weights[k]) * means[k] for k in ALL_FIELDS)


def compare(predicted: FieldState, target: FieldState) -> Dict[str, torch.Tensor]:
    return {k: getattr(predicted, k) == getattr(target, k) for k in ALL_FIELDS}


def core_exact_rows(correct: Dict[str, torch.Tensor]) -> torch.Tensor:
    per_field = [correct[k].reshape(correct[k].shape[0], -1).all(-1) for k in CORE_FIELDS]
    return torch.stack(per_field, -1).all(-1)


def flatten_core(values: Dict[str, torch.Tensor]) -> torch.Tensor:
    """[B, 5n+4] view of core cells: node fields first, then graph fields (v excluded)."""
    rows = values[CORE_FIELDS[0]].shape[0]
    return torch.cat([values[k].reshape(rows, -1) for k in CORE_FIELDS], -1)
