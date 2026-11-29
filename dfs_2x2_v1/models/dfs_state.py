"""Torch-side DFS hint state, teacher slicing, and loss/accuracy per CLRS field."""
from dataclasses import dataclass, fields as dataclass_fields
from typing import Dict

import torch
import torch.nn.functional as F

CLRS_TIME_TICK: float = 0.01
NUM_COLORS: int = 3
POINTER_FIELDS: tuple = ('pi_h', 's_prev')
TICK_FIELDS: tuple = ('d', 'f')
MASK_ONE_FIELDS: tuple = ('s', 'u', 'v', 's_last')
ALL_FIELDS: tuple = POINTER_FIELDS + ('color',) + TICK_FIELDS + MASK_ONE_FIELDS + ('time',)
CORE_FIELDS: tuple = tuple(f for f in ALL_FIELDS if f != 'v')


@dataclass
class FieldState:
    """Decoded or teacher fields. Node fields [B, n]; mask_one/time [B]. Ticks are float."""
    pi_h: torch.Tensor
    s_prev: torch.Tensor
    color: torch.Tensor
    d: torch.Tensor
    f: torch.Tensor
    s: torch.Tensor
    u: torch.Tensor
    v: torch.Tensor
    s_last: torch.Tensor
    time: torch.Tensor

    def as_dict(self) -> Dict[str, torch.Tensor]:
        return {f.name: getattr(self, f.name) for f in dataclass_fields(self)}

    def clone(self) -> 'FieldState':
        return FieldState(**{k: v.clone() for k, v in self.as_dict().items()})


@dataclass
class FieldLogits:
    pointers: Dict[str, torch.Tensor]
    color: torch.Tensor
    ticks: Dict[str, torch.Tensor]
    mask_one: Dict[str, torch.Tensor]
    time: torch.Tensor


def slice_teacher(batch: Dict[str, torch.Tensor], steps: torch.Tensor) -> FieldState:
    """Teacher hint at per-row step index; batch hints are [B, T, ...]."""
    rows: torch.Tensor = torch.arange(steps.shape[0], device=steps.device)
    values: Dict[str, torch.Tensor] = {name: batch[name][rows, steps] for name in ALL_FIELDS}
    for name in TICK_FIELDS + ('time',):
        values[name] = values[name].float()
    for name in POINTER_FIELDS + ('color',) + MASK_ONE_FIELDS:
        values[name] = values[name].long()
    return FieldState(**values)


def decode_fields(logits: FieldLogits) -> FieldState:
    values: Dict[str, torch.Tensor] = {k: v.argmax(-1) for k, v in logits.pointers.items()}
    values.update({k: v.argmax(-1) for k, v in logits.mask_one.items()})
    values.update({k: v.round().clamp_min(0) for k, v in logits.ticks.items()})
    values['color'] = logits.color.argmax(-1)
    values['time'] = logits.time.round().clamp_min(0)
    return FieldState(**values)


def compute_field_losses(logits: FieldLogits, target: FieldState) -> Dict[str, torch.Tensor]:
    """Per-row losses [B] for every CLRS field. Ticks use MSE in tick units."""
    losses: Dict[str, torch.Tensor] = {}
    for name, value in logits.pointers.items():
        losses[name] = F.cross_entropy(value.transpose(1, 2), getattr(target, name), reduction='none').mean(-1)
    losses['color'] = F.cross_entropy(logits.color.transpose(1, 2), target.color, reduction='none').mean(-1)
    for name, value in logits.ticks.items():
        losses[name] = (value - getattr(target, name)).square().mean(-1)
    for name, value in logits.mask_one.items():
        losses[name] = F.cross_entropy(value, getattr(target, name), reduction='none')
    losses['time'] = (logits.time - target.time).square()
    return losses


def compare_fields(predicted: FieldState, target: FieldState) -> Dict[str, torch.Tensor]:
    """Boolean correctness per cell: node fields [B, n], graph fields [B]."""
    return {name: getattr(predicted, name) == getattr(target, name) for name in ALL_FIELDS}
