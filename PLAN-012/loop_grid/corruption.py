"""A single intervention at a round boundary, shared by both feedback types."""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Swap:
    after_round: int
    requested: torch.Tensor  # Bernoulli draws on eligible slots
    applied: torch.Tensor    # requested slots with an available different-value donor
    donor: torch.Tensor      # batch index of the donor at the same slot address
    donor_slots: torch.Tensor | None = None

    def replace(self, state):
        """Read all donors before writing. Do not backpropagate into another example."""
        slots = torch.arange(state.size(1), device=state.device)
        donor_state = state[self.donor, slots if self.donor_slots is None else self.donor_slots].detach()
        mask = self.applied if state.ndim == 2 else self.applied.unsqueeze(-1)
        return torch.where(mask, donor_state, state)


def plan_swap(graph, targets, cfg, rng):
    device = rng.device
    last_boundary = targets.size(0) - 1
    if cfg.scope == "frontier":
        last_boundary = min(last_boundary, int(graph.layer[-1]))
    boundary = cfg.after_round
    if boundary == "random":
        boundary = torch.randint(1, last_boundary + 1, (), generator=rng, device=device).item()
    eligible = (graph.layer > 0) & (graph.layer <= boundary)
    if cfg.scope == "frontier":
        eligible = graph.layer == boundary

    truth = targets[boundary - 1]
    requested = eligible & (torch.rand(truth.shape, generator=rng, device=device) < cfg.slot_rate)
    # [recipient, donor, slot]. Random priorities choose uniformly among eligible donors.
    different = truth[:, None, :] != truth[None, :, :]
    priorities = torch.rand(different.shape, generator=rng, device=device)
    donor = priorities.masked_fill(~different, -1).argmax(dim=1)
    return Swap(boundary, requested, requested & different.any(dim=1), donor)
