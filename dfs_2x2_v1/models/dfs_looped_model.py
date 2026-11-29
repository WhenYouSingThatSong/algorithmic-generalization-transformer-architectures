"""One looped Transformer for all four DFS groups.

Every group owns exactly the same modules. The ONLY representation difference is
the recurrent feedback:
  discrete   : argmax/rounded CLRS fields -> StateEncoder (optionally straight-through)
  continuous : 'latent_direct'           -> encoder output Z
               'soft_fields_plus_hidden' -> StateEncoder(soft fields) + HiddenInput(Z)
Teacher anchors are always StateEncoder(one-hot teacher fields), hidden = 0.
"""
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
from torch import nn

from dfs_state import CLRS_TIME_TICK, MASK_ONE_FIELDS, NUM_COLORS, POINTER_FIELDS, TICK_FIELDS, FieldLogits, FieldState

STATE_FEATURES: int = NUM_COLORS + 4 + 1 + len(MASK_ONE_FIELDS) + 3 * len(POINTER_FIELDS)
GRAPH_FEATURES: int = 4
EDGE_BIAS_FEATURES: int = 3
CONTINUOUS_FEEDBACK_MODES: tuple = ('latent_direct', 'soft_fields_plus_hidden')
DISCRETE_GRADIENT_MODES: tuple = ('none', 'straight_through')


@dataclass(frozen=True)
class GroupSpec:
    name: str
    is_continuous: bool
    has_self_correction: bool


@dataclass(frozen=True)
class FeedbackOptions:
    """Experiment-wide options; identical for all four groups."""
    continuous_feedback: str = 'soft_fields_plus_hidden'
    discrete_gradient: str = 'straight_through'

    def __post_init__(self) -> None:
        assert self.continuous_feedback in CONTINUOUS_FEEDBACK_MODES
        assert self.discrete_gradient in DISCRETE_GRADIENT_MODES


GROUPS: Dict[str, GroupSpec] = {
    'A': GroupSpec('A', is_continuous=False, has_self_correction=False),
    'B': GroupSpec('B', is_continuous=False, has_self_correction=True),
    'C': GroupSpec('C', is_continuous=True, has_self_correction=False),
    'D': GroupSpec('D', is_continuous=True, has_self_correction=True),
}


@dataclass
class StateDistributions:
    """Per-field distributions: pointers [B,n,n], color [B,n,3], masks [B,n], ticks [B,n], time [B]."""
    pointers: Dict[str, torch.Tensor]
    color: torch.Tensor
    masks: Dict[str, torch.Tensor]
    ticks: Dict[str, torch.Tensor]
    time: torch.Tensor


def one_hot(index: torch.Tensor, classes: int) -> torch.Tensor:
    return torch.nn.functional.one_hot(index, classes).float()


def distributions_from_fields(state: FieldState) -> StateDistributions:
    node_count: int = state.pi_h.shape[1]
    return StateDistributions(
        pointers={k: one_hot(getattr(state, k), node_count) for k in POINTER_FIELDS},
        color=one_hot(state.color, NUM_COLORS),
        masks={k: one_hot(getattr(state, k), node_count) for k in MASK_ONE_FIELDS},
        ticks={k: getattr(state, k).float() for k in TICK_FIELDS}, time=state.time.float())


def harden(probabilities: torch.Tensor, is_straight_through: bool) -> torch.Tensor:
    hard: torch.Tensor = one_hot(probabilities.argmax(-1), probabilities.shape[-1])
    return hard + probabilities - probabilities.detach() if is_straight_through else hard


def harden_scalar(value: torch.Tensor, is_straight_through: bool) -> torch.Tensor:
    hard: torch.Tensor = value.detach().round().clamp_min(0)
    return hard + value - value.detach() if is_straight_through else hard


def distributions_from_logits(logits: FieldLogits, is_hard: bool, is_straight_through: bool) -> StateDistributions:
    convert = (lambda p: harden(p, is_straight_through)) if is_hard else (lambda p: p)
    convert_scalar = (lambda v: harden_scalar(v, is_straight_through)) if is_hard else (lambda v: v.clamp_min(0))
    return StateDistributions(
        pointers={k: convert(v.softmax(-1)) for k, v in logits.pointers.items()},
        color=convert(logits.color.softmax(-1)),
        masks={k: convert(v.softmax(-1)) for k, v in logits.mask_one.items()},
        ticks={k: convert_scalar(v) for k, v in logits.ticks.items()}, time=convert_scalar(logits.time))


def describe_pointer(pointer: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
    target_position: torch.Tensor = (pointer @ position[..., None]).squeeze(-1)
    is_self: torch.Tensor = torch.diagonal(pointer, dim1=1, dim2=2)
    return torch.stack((is_self, target_position, target_position - position), -1)


def build_state_features(state: StateDistributions, position: torch.Tensor) -> torch.Tensor:
    node_count: int = position.shape[1]
    d, f = state.ticks['d'], state.ticks['f']
    ticks: torch.Tensor = torch.stack((d * CLRS_TIME_TICK, f * CLRS_TIME_TICK, d.clamp(0, 1), f.clamp(0, 1)), -1)
    time: torch.Tensor = (state.time * CLRS_TIME_TICK)[:, None, None].expand(-1, node_count, 1)
    masks: torch.Tensor = torch.stack([state.masks[k] for k in MASK_ONE_FIELDS], -1)
    pointers = [describe_pointer(state.pointers[k], position) for k in POINTER_FIELDS]
    return torch.cat([state.color, ticks, time, masks] + pointers, -1)


def build_graph_features(adjacency: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
    node_count: int = position.shape[1]
    self_loop: torch.Tensor = torch.diagonal(adjacency, dim1=1, dim2=2)
    return torch.stack((position, adjacency.sum(2) / node_count, adjacency.sum(1) / node_count, self_loop), -1)


class StateEncoder(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        # Final LayerNorm keeps encoded states on the scale of the encoder's LayerNorm output Z.
        self.net = nn.Sequential(nn.Linear(STATE_FEATURES, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                                 nn.LayerNorm(hidden))

    def forward(self, state: StateDistributions, position: torch.Tensor) -> torch.Tensor:
        return self.net(build_state_features(state, position))


class FieldHeads(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.query = nn.ModuleDict({k: nn.Linear(hidden, hidden) for k in POINTER_FIELDS})
        self.key = nn.ModuleDict({k: nn.Linear(hidden, hidden) for k in POINTER_FIELDS})
        self.edge_bias = nn.ModuleDict({k: nn.Linear(EDGE_BIAS_FEATURES, 1) for k in POINTER_FIELDS})
        self.color = nn.Linear(hidden, NUM_COLORS)
        self.ticks = nn.Linear(hidden, len(TICK_FIELDS))
        self.mask_one = nn.Linear(hidden, len(MASK_ONE_FIELDS))
        self.time = nn.Linear(hidden, 1)
        self.scale: float = hidden ** -0.5

    def score_pointer(self, name: str, latent: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        scores: torch.Tensor = self.query[name](latent) @ self.key[name](latent).transpose(1, 2) * self.scale
        return scores + self.edge_bias[name](edges).squeeze(-1)

    def forward(self, latent: torch.Tensor, edges: torch.Tensor) -> FieldLogits:
        ticks, masks = self.ticks(latent), self.mask_one(latent)
        return FieldLogits(
            pointers={k: self.score_pointer(k, latent, edges) for k in POINTER_FIELDS},
            color=self.color(latent),
            ticks={k: ticks[..., i] for i, k in enumerate(TICK_FIELDS)},
            mask_one={k: masks[..., i] for i, k in enumerate(MASK_ONE_FIELDS)},
            time=self.time(latent.mean(1)).squeeze(-1))


class DfsLoopedModel(nn.Module):
    def __init__(self, group: GroupSpec, encoder: nn.Module, hidden: int, options: FeedbackOptions) -> None:
        super().__init__()
        self.group = group
        self.options = options
        self.graph_encoder = nn.Linear(GRAPH_FEATURES, hidden)
        self.state_encoder = StateEncoder(hidden)
        # Present in every group for an identical parameter inventory; only used by
        # continuous groups under 'soft_fields_plus_hidden'.
        self.hidden_input = nn.Linear(hidden, hidden, bias=False)
        self.input_projection = nn.Linear(4 * hidden, hidden)
        self.encoder = encoder
        self.heads = FieldHeads(hidden)

    def encode_anchor(self, state: FieldState, graph: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.state_encoder(distributions_from_fields(state), graph['pos'])

    def step(self, recurrent: torch.Tensor, graph: Dict[str, torch.Tensor]) -> Tuple[FieldLogits, torch.Tensor]:
        adjacency: torch.Tensor = graph['A']
        out_messages: torch.Tensor = adjacency @ recurrent / adjacency.sum(2, keepdim=True).clamp_min(1)
        in_messages: torch.Tensor = adjacency.transpose(1, 2) @ recurrent / adjacency.sum(1)[..., None].clamp_min(1)
        node_input: torch.Tensor = torch.cat((self.graph_encoder(graph['graph_features']), recurrent,
                                              out_messages, in_messages), -1)
        latent: torch.Tensor = self.encoder(self.input_projection(node_input))
        return self.heads(latent, graph['edge_features']), latent

    def feed_back(self, logits: FieldLogits, latent: torch.Tensor, graph: Dict[str, torch.Tensor]) -> torch.Tensor:
        if not self.group.is_continuous:
            is_straight_through: bool = self.options.discrete_gradient == 'straight_through'
            return self.state_encoder(distributions_from_logits(logits, True, is_straight_through), graph['pos'])
        if self.options.continuous_feedback == 'latent_direct':
            return latent
        soft: StateDistributions = distributions_from_logits(logits, False, False)
        return self.state_encoder(soft, graph['pos']) + self.hidden_input(latent)


def prepare_graph(adjacency: torch.Tensor, position: torch.Tensor) -> Dict[str, torch.Tensor]:
    adjacency = adjacency.float()
    eye: torch.Tensor = torch.eye(adjacency.shape[1], device=adjacency.device).expand_as(adjacency)
    return dict(A=adjacency, pos=position.float(), graph_features=build_graph_features(adjacency, position.float()),
                edge_features=torch.stack((adjacency, adjacency.transpose(1, 2), eye), -1))
