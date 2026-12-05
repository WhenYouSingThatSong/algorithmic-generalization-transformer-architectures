"""One simultaneous whole-slot substitution before a following round."""
import torch

from loop_grid.corruption import Swap


class Intervention:
    def __init__(self, task, instance, rounds, probability, rng, after_round=None):
        if rounds < 2 or not 0 <= probability <= 1:
            raise ValueError("A swap requires at least two rounds and a probability in [0,1].")
        if probability > 0 and instance.graph.initial.size(0) < 2:
            raise ValueError("Cross-graph swaps require batch_size >= 2.")
        if after_round is not None and not 1 <= after_round < rounds:
            raise ValueError("after_round must be before the last round.")
        self.after_round = (torch.randint(1, rounds, (), generator=rng, device=rng.device).item()
                            if after_round is None else after_round)
        self.task = task
        self.instance = instance
        self.probability = probability
        self.rng = rng
        self.swap = None

    @torch.no_grad()
    def plan(self, ids):
        b, n = ids.shape
        device = ids.device
        fixed = self.instance.graph.fixed
        rows = torch.arange(b, device=device)
        slot_priorities = torch.rand((b, n), generator=self.rng, device=device)
        slots = slot_priorities.masked_fill(fixed, -1).argmax(-1)
        requested = torch.zeros_like(fixed)
        requested[rows, slots] = torch.rand(b, generator=self.rng, device=device) < self.probability
        options = ids[:, slots].T  # [recipient, donor] at the recipient's selected address
        okay = self.task.donor_ok(self.instance, self.after_round, ids, rows, slots, options)
        okay &= ~fixed[:, slots].T
        priorities = torch.rand((b, b), generator=self.rng, device=device)
        donor = torch.zeros_like(ids)
        donor[rows, slots] = priorities.masked_fill(~okay, -1).argmax(-1)
        applied = requested.clone()
        applied[rows, slots] &= okay.any(-1)
        self.swap = Swap(self.after_round, requested, applied, donor)
        return self.swap
