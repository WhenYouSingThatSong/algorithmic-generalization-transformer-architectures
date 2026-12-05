"""Finite-state composition with a fixed library of random maps."""
import torch

from ..tasks import World

PRESETS = {f"fsc-s{s}-f{f}-a{a}": (s, f, a / 100)
           for s in (16, 32) for f in (8, 16) for a in (50, 100)}


def build(states, functions, fraction_bijective, *, seed):
    rng = torch.Generator().manual_seed(seed)
    maps = torch.stack([torch.randperm(states, generator=rng) for _ in range(functions)], dim=1)
    for i in torch.randperm(functions, generator=rng)[int(functions * fraction_bijective):]:
        column = torch.randint(states, (states,), generator=rng)
        while column.unique().numel() == states:
            column = torch.randint(states, (states,), generator=rng)
        maps[:, i] = column
    return World(maps, torch.arange(functions).repeat(states, 1), operator_offset=states)
