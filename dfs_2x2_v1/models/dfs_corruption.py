"""Semantic corruption of a teacher DFS anchor state (shared by groups B and D).

Candidates follow the paper's `last` strategy: cells written by the transition
that produced the anchor hint. Replacement values are uniform over the field's
legal domain and MAY equal the original value, as in the paper's VALUE
corruption, so planned, applied and actually-changed counts are all recorded.
`v` is excluded: CLRS never reads it, so corrupting it cannot test recovery.
"""
from dataclasses import dataclass
from typing import Dict, Tuple

import torch

from dfs_state import NUM_COLORS, FieldState

NODE_CORRUPTIBLE: tuple = ('pi_h', 's_prev', 'color', 'd', 'f')
GRAPH_CORRUPTIBLE: tuple = ('s_last', 'u', 'time')
ERROR_FAMILY: Dict[str, str] = dict(pi_h='parent', s_prev='stack', s_last='stack', color='visit',
                                    d='timestamp', f='timestamp', time='timestamp', u='control')


@dataclass(frozen=True)
class CorruptionConfig:
    batch_probability: float = 0.05
    cell_probability: float = 0.5


@dataclass
class CorruptionRecord:
    """Boolean masks per field: node fields [B, n], graph fields [B]."""
    candidate: Dict[str, torch.Tensor]
    selected: Dict[str, torch.Tensor]
    changed: Dict[str, torch.Tensor]
    is_batch_corrupted: bool


def find_written_cells(anchor: FieldState, previous: FieldState) -> Dict[str, torch.Tensor]:
    return {k: getattr(anchor, k) != getattr(previous, k) for k in NODE_CORRUPTIBLE + GRAPH_CORRUPTIBLE}


def sample_replacement(name: str, anchor: FieldState, shape: torch.Size, generator: torch.Generator) -> torch.Tensor:
    node_count: int = anchor.pi_h.shape[1]
    device: torch.device = anchor.pi_h.device
    if name in ('pi_h', 's_prev', 's_last', 'u'):
        return torch.randint(node_count, shape, generator=generator, device=device)
    if name == 'color':
        return torch.randint(NUM_COLORS, shape, generator=generator, device=device)
    upper: torch.Tensor = (anchor.time if name in ('d', 'f') else torch.full_like(anchor.time, 2 * node_count))
    upper = upper.reshape(-1, *([1] * (len(shape) - 1))).expand(shape)
    draw: torch.Tensor = torch.rand(shape, generator=generator, device=device)
    return torch.floor(draw * (upper + 1)).to(anchor.time.dtype)


def corrupt_anchor(anchor: FieldState, previous: FieldState, has_previous: torch.Tensor,
                   config: CorruptionConfig, generator: torch.Generator) -> Tuple[FieldState, CorruptionRecord]:
    corrupted: FieldState = anchor.clone()
    candidate: Dict[str, torch.Tensor] = find_written_cells(anchor, previous)
    is_batch: bool = bool(torch.rand((), generator=generator, device=has_previous.device) < config.batch_probability)
    selected, changed = {}, {}
    for name, cells in candidate.items():
        row_mask: torch.Tensor = has_previous.reshape(-1, *([1] * (cells.dim() - 1)))
        cells = cells & row_mask
        candidate[name] = cells
        draw: torch.Tensor = torch.rand(cells.shape, generator=generator, device=cells.device)
        selected[name] = cells & (draw < config.cell_probability) & is_batch
        replacement: torch.Tensor = sample_replacement(name, anchor, cells.shape, generator)
        setattr(corrupted, name, torch.where(selected[name], replacement, getattr(anchor, name)))
        changed[name] = getattr(corrupted, name) != getattr(anchor, name)
    return corrupted, CorruptionRecord(candidate, selected, changed, is_batch)
