"""Knowledge-graph walks: permutation relations with a restricted outgoing set."""
import torch

from ..tasks import World

PRESETS = {f"kg-r{r}-d{d}": (100, r, d)
           for r, d in ((10, 5), (10, 10), (20, 5), (20, 10), (8, 8), (12, 12))}


def build(entities, relations, degree, *, seed):
    rng = torch.Generator().manual_seed(seed)
    maps = torch.stack([torch.randperm(entities, generator=rng) for _ in range(relations)], dim=1)
    allowed = torch.stack([torch.randperm(relations, generator=rng)[:degree] for _ in range(entities)])
    return World(maps, allowed, operator_offset=entities)
