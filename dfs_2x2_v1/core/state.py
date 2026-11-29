"""Recurrent loop state shared by the four groups; only `latent` changes the feedback.

discrete  : exact one-hot / integer fields forward, straight-through backward; hidden is zero.
continuous: softmax categoricals and unrounded scalars, plus the encoder output Z as hidden.
The encoded input is StateEncoder(fields) + HiddenInput(hidden); HiddenInput has no bias, so a
zero hidden contributes exactly nothing and the discrete path equals DfsLoopedModel.feed_back.
"""
from dataclasses import dataclass
from typing import Dict

import torch

from dfs_looped_model import DfsLoopedModel, StateDistributions, distributions_from_fields, distributions_from_logits
from dfs_state import MASK_ONE_FIELDS, POINTER_FIELDS, TICK_FIELDS, FieldLogits, FieldState, slice_teacher

Batch = Dict[str, torch.Tensor]


@dataclass
class LoopState:
    fields: StateDistributions
    hidden: torch.Tensor


def is_continuous(model: DfsLoopedModel) -> bool:
    return model.group.is_continuous


def zero_hidden(batch: Batch, model: DfsLoopedModel) -> torch.Tensor:
    graphs, node_count = batch['pos'].shape
    return torch.zeros(graphs, node_count, model.hidden_input.in_features, device=batch['pos'].device)


def teacher_fields(batch: Batch, step: int) -> FieldState:
    return slice_teacher(batch, torch.full((batch['pos'].shape[0],), step, dtype=torch.long, device=batch['pos'].device))


def initial_state(model: DfsLoopedModel, batch: Batch) -> LoopState:
    """CLRS hint 0 is a function of n only, so no teacher information enters the rollout."""
    return LoopState(distributions_from_fields(teacher_fields(batch, 0)), zero_hidden(batch, model))


def teacher_state(batch: Batch, step: int, hidden: torch.Tensor) -> LoopState:
    return LoopState(distributions_from_fields(teacher_fields(batch, step)), hidden)


def encode(model: DfsLoopedModel, state: LoopState, graph: Batch) -> torch.Tensor:
    encoded: torch.Tensor = model.state_encoder(state.fields, graph['pos'])
    return encoded + model.hidden_input(state.hidden) if is_continuous(model) else encoded


def straight_through(hard: torch.Tensor, soft: torch.Tensor) -> torch.Tensor:
    # (soft - soft.detach()) is exactly zero, so the forward value is bit-identical to `hard`.
    return hard + (soft - soft.detach())


def harden(probabilities: torch.Tensor) -> torch.Tensor:
    hard = torch.nn.functional.one_hot(probabilities.argmax(-1), probabilities.shape[-1]).to(probabilities.dtype)
    return straight_through(hard, probabilities)


def harden_scalar(value: torch.Tensor) -> torch.Tensor:
    return straight_through(value.detach().round().clamp_min(0), value)


def discrete_fields(soft: StateDistributions) -> StateDistributions:
    return StateDistributions(pointers={k: harden(v) for k, v in soft.pointers.items()}, color=harden(soft.color),
                              masks={k: harden(v) for k, v in soft.masks.items()},
                              ticks={k: harden_scalar(v) for k, v in soft.ticks.items()}, time=harden_scalar(soft.time))


def feedback(model: DfsLoopedModel, logits: FieldLogits, latent: torch.Tensor) -> LoopState:
    soft: StateDistributions = distributions_from_logits(logits, False, False)
    if is_continuous(model):
        return LoopState(soft, latent)
    return LoopState(discrete_fields(soft), torch.zeros_like(latent))


def decode(fields: StateDistributions) -> FieldState:
    values: Dict[str, torch.Tensor] = {k: fields.pointers[k].argmax(-1) for k in POINTER_FIELDS}
    values.update({k: fields.masks[k].argmax(-1) for k in MASK_ONE_FIELDS})
    values.update({k: fields.ticks[k].detach().round().clamp_min(0) for k in TICK_FIELDS})
    values['color'] = fields.color.argmax(-1)
    values['time'] = fields.time.detach().round().clamp_min(0)
    return FieldState(**values)


def replace_rows(state: LoopState, replacement: LoopState, rows: torch.Tensor) -> LoopState:
    """Rows where `rows` is True take `replacement`; used for per-graph interventions."""
    pick = lambda new, old: torch.where(rows.reshape(-1, *([1] * (old.dim() - 1))), new, old)
    fields = StateDistributions(
        pointers={k: pick(replacement.fields.pointers[k], v) for k, v in state.fields.pointers.items()},
        color=pick(replacement.fields.color, state.fields.color),
        masks={k: pick(replacement.fields.masks[k], v) for k, v in state.fields.masks.items()},
        ticks={k: pick(replacement.fields.ticks[k], v) for k, v in state.fields.ticks.items()},
        time=pick(replacement.fields.time, state.fields.time))
    return LoopState(fields, pick(replacement.hidden, state.hidden))


def detach_state(state: LoopState) -> LoopState:
    """Same values, no gradient path into earlier steps; the forward rollout is unchanged."""
    fields = StateDistributions(
        pointers={k: v.detach() for k, v in state.fields.pointers.items()}, color=state.fields.color.detach(),
        masks={k: v.detach() for k, v in state.fields.masks.items()},
        ticks={k: v.detach() for k, v in state.fields.ticks.items()}, time=state.fields.time.detach())
    return LoopState(fields, state.hidden.detach())
