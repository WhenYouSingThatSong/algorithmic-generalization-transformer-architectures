"""One simultaneous whole-slot substitution before a following round."""
import torch

from loop_grid.corruption import Swap


class Planned:
    """Replay an already selected event using the model's own natural writes."""
    def __init__(self, swap):
        self.after_round = swap.after_round
        self.swap = swap

    def plan(self, ids):
        return self.swap


class Noise:
    def __init__(self, plan, scale, rng):
        self.requested, self.applied = plan.requested, plan.applied
        self.scale, self.rng = scale, rng

    def replace(self, state):
        if state.ndim != 3:
            raise ValueError("Gaussian control needs continuous feedback.")
        noise = torch.randn(state.shape, generator=self.rng, device=state.device, dtype=state.dtype)
        norm = state.detach().norm(dim=-1, keepdim=True) / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return torch.where(self.applied[..., None], state + noise * norm * self.scale, state)


class Intervention:
    def __init__(self, task, instance, rounds, probability, rng, after_round=None, *, cfg=None):
        if cfg is not None:
            cfg.validate_intervention()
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
        self.cfg = cfg
        self.errors = {}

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
        cross_slot = self.cfg is not None and self.cfg.cross_slot_pool
        if cross_slot:
            donor_rows = rows.repeat_interleave(n).expand(b, -1)
            donor_slots = torch.arange(n, device=device).repeat(b).expand(b, -1)
        else:
            donor_rows = rows.expand(b, -1)
            donor_slots = slots[:, None].expand_as(donor_rows)
        options = ids[donor_rows, donor_slots]
        okay = self.task.donor_ok(self.instance, self.after_round, ids, rows, slots, options)
        cfg = self.cfg
        if cfg is not None and cfg.swap_mode == "same_readout_swap":
            okay = options == ids[rows, slots, None]
            if self.instance.trace is not None:
                okay &= ids[rows, slots, None] == self.instance.trace[self.after_round-1, rows, slots, None]
            else:
                okay &= self.task.conflicts(self.instance.graph, ids)[rows, slots, None] == 0
        if cfg is not None and cfg.require_clean_donor:
            clean = (ids == self.instance.trace[self.after_round-1] if self.instance.trace is not None
                     else self.task.conflicts(self.instance.graph, ids) == 0)
            okay &= clean[donor_rows, donor_slots]
        if cfg is not None and cfg.error_mode != "any":
            old = ids[rows, slots, None]
            if cfg.error_mode == "below_optimal":
                okay &= options < self.instance.solution[rows, slots, None]
            elif cfg.error_mode == "underestimate":
                okay &= options < old
            else:
                okay &= options > old
        okay &= ~fixed[donor_rows, donor_slots] & (donor_rows != rows[:, None])
        self.available = int(okay.any(-1).sum())
        priorities = torch.rand(okay.shape, generator=self.rng, device=device)
        picked = priorities.masked_fill(~okay, -1).argmax(-1)
        donor = torch.zeros_like(ids)
        addresses = torch.zeros_like(ids)
        donor[rows, slots] = donor_rows[rows, picked]
        addresses[rows, slots] = donor_slots[rows, picked]
        applied = requested.clone()
        applied[rows, slots] &= okay.any(-1)
        self.swap = Swap(self.after_round, requested, applied, donor, addresses)
        if cfg is not None and cfg.swap_mode == "gaussian_noise":
            self.swap = Noise(self.swap, cfg.noise_scale, self.rng)
        return self.swap

    @torch.no_grad()
    def observe(self, before, after):
        self.handover_ids = after
        m = self.swap.applied
        self.errors = {"changed_readout": int(((before != after) & m).sum())}
        if self.instance.trace is not None:
            truth = self.instance.trace[self.after_round-1]
            self.errors.update(overestimate=int(((after > truth) & m).sum()),
                               underestimate=int(((after < truth) & m).sum()),
                               below_optimal=int(((after < self.instance.solution) & m).sum()),
                               to_infinity=int(((after == self.task.infinity) & (before != after) & m).sum()),
                               from_infinity=int(((before == self.task.infinity) & (before != after) & m).sum()))
