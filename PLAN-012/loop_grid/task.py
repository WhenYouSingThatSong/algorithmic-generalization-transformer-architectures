"""Immutable input fields and an independent synchronous min-plus oracle."""
from dataclasses import dataclass

import torch

from .config import TaskConfig


@dataclass(frozen=True)
class Graph:
    # Slot order is topological. Source parent/weight fields have dedicated padding IDs.
    parents: torch.Tensor  # [batch, slots, 2], global slot addresses
    weights: torch.Tensor  # [batch, slots, 2]
    initial: torch.Tensor  # [batch, slots], source values followed by EMPTY
    layer: torch.Tensor    # [slots]


def sample_graph(cfg: TaskConfig, batch_size: int, rng: torch.Generator):
    width = cfg.layer_width
    device = rng.device
    internal = (batch_size, cfg.depth, width)
    first = torch.randint(width, internal, generator=rng, device=device)
    offset = torch.randint(1, width, internal, generator=rng, device=device)
    second = (first + offset) % width
    base = torch.arange(cfg.depth, device=device)[None, :, None, None] * width
    pairs = (torch.stack((first, second), dim=-1) + base).reshape(batch_size, -1, 2)
    padding = torch.full((batch_size, width, 2), cfg.slots, device=device)
    parents = torch.cat((padding, pairs), dim=1)
    costs = torch.randint(cfg.edge_max + 1, pairs.shape, generator=rng, device=device)
    weights = torch.cat((torch.full_like(padding, cfg.edge_max + 1), costs), dim=1)
    initial = torch.full((batch_size, cfg.slots), cfg.empty, device=device)
    initial[:, :width] = torch.randint(cfg.source_max + 1, (batch_size, width), generator=rng, device=device)
    layer = torch.arange(cfg.slots, device=device) // width
    return Graph(parents, weights, initial, layer)


def oracle(graph: Graph, cfg: TaskConfig):
    """Target after each round, shape [rounds, batch, slots]; round 1 resolves layer 1."""
    values = graph.initial.clone()
    for layer in range(1, cfg.depth + 1):
        slots = slice(layer * cfg.layer_width, (layer + 1) * cfg.layer_width)
        parents = graph.parents[:, slots]
        parent_values = values.gather(1, parents.flatten(1)).reshape_as(parents)
        values[:, slots] = (parent_values + graph.weights[:, slots]).amin(dim=-1)
    rounds = torch.arange(1, cfg.rounds + 1, device=values.device)
    return torch.where(graph.layer <= rounds[:, None, None], values, cfg.empty)
