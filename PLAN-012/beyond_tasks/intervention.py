"""Whole-slot MR exchanges. Oracle trajectories select events, never enter model inputs."""
from collections import Counter

import torch


def continuations(world, batch, step, recipients, donors):
    """Run each recipient suffix on its donor prefix. Keep invalid KG paths separate."""
    state = batch.trace[donors, step].clone()
    legal = torch.ones_like(state, dtype=torch.bool)
    for pos in range(step + 1, batch.tokens.size(1)):
        active = pos < batch.lengths[recipients]
        op = (batch.tokens[recipients, pos] - world.operator_offset).clamp(0, world.transitions.size(1) - 1)
        legal &= ~active | (world.allowed[state] == op[:, None]).any(-1)
        state = torch.where(active, world.transitions[state, op], state)
    return state, legal


def candidate_pairs(world, batch, step, *, three=False, same_state=False):
    """Return recipient-by-donor eligibility and pair-level oracle denominators (CPU)."""
    b = len(batch.lengths)
    mask = torch.zeros((b, b), dtype=torch.bool)
    counts = Counter()
    if step >= batch.trace.size(1):
        return mask, counts
    same_length = batch.lengths[:, None] == batch.lengths
    has_suffix = batch.lengths > step + 1
    different_state = batch.trace[:, step, None] != batch.trace[:, step]
    pool = same_length & has_suffix[:, None] & ~torch.eye(b, dtype=torch.bool)
    pool &= ~different_state if same_state else different_state
    r, d = pool.nonzero(as_tuple=True)
    if r.numel():
        cf, legal = continuations(world, batch, step, r, d)
        a, other = batch.answers[r], batch.answers[d]
        counts.update(candidate_pairs=len(r), illegal_suffix_pairs=int((~legal).sum()),
                      coalesced_pairs=int((legal & (cf == a)).sum()))
        keep = legal if same_state else legal & (cf != a)
        if three:
            keep &= (cf != other) & (a != other)
        mask[r, d] = keep
    return mask, counts


class MRExchange:
    """One boundary per batch. All donors are read before any recipient is overwritten."""
    def __init__(self, batch, step, site, after_round, candidates, probability, rng, *,
                 mode="semantic_swap", require_decoded=False, noise_scale=1.0, position=None, observe_readout=False):
        if step < 1 or after_round < 1 or not 0 <= probability <= 1 or noise_scale < 0:
            raise ValueError("Invalid exchange boundary, reference step, probability or noise scale.")
        if site not in ("eq", "prefix_pos", "prefix_slice"):
            raise ValueError("Unknown intervention site")
        if position is not None and (position < 0 or site == "eq"):
            raise ValueError("Explicit nonnegative positions apply to prefix interventions.")
        if mode not in ("semantic_swap", "same_state_swap", "gaussian_noise"):
            raise ValueError("Unknown intervention mode")
        self.batch, self.step, self.site = batch, step, site
        self.position = step if position is None else position
        self.after_round, self.candidates = after_round, candidates
        self.probability, self.rng = probability, rng
        self.mode, self.require_decoded, self.noise_scale = mode, require_decoded, noise_scale
        self.observe_readout = observe_readout
        self.counts = Counter(examples=len(batch.lengths), active=0, requested=0, available=0,
                              applied=0, applied_slots=0, remaining_rounds_sum=0)
        self.rows = torch.empty(0, dtype=torch.long)
        self.donors = self.rows

    def apply(self, state, active_rounds, readout):
        lengths = self.batch.lengths
        # The boundary is one-based; both participants must have a subsequent pass.
        live = (active_rounds.detach().cpu() > self.after_round) & (lengths > self.step + 1)
        pos = lengths if self.site == "eq" else torch.full_like(lengths, self.position)
        if self.site != "eq":
            live &= pos < lengths
        pool = self.candidates & live[:, None] & live[None, :]
        if self.require_decoded and live.any():
            with torch.no_grad():
                where = pos.clamp_max(state.size(1) - 1).to(state.device)
                ids = readout(state[torch.arange(len(pos), device=state.device), where]).argmax(-1).cpu()
                good = ids == self.batch.trace[:, self.step]
            pool &= good[:, None] & good[None, :]
        available = pool.any(1)
        requested = live & (torch.rand(len(live), generator=self.rng) < self.probability)
        self.rows = (requested & available).nonzero().flatten()
        ranks = torch.rand(pool.shape, generator=self.rng)
        self.donors = ranks.masked_fill(~pool, -1).argmax(1)[self.rows]
        selected = len(self.rows)
        self.counts.update(active=int(live.sum()), requested=int(requested.sum()), available=int(available.sum()),
                           applied=selected, applied_slots=selected * (self.position + 1 if self.site == "prefix_slice" else 1),
                           remaining_rounds_sum=int((active_rounds.cpu()[self.rows] - self.after_round).sum()))
        if not selected:
            return state
        rows, donors = self.rows.to(state.device), self.donors.to(state.device)
        if self.observe_readout:
            with torch.no_grad():
                addr = pos.to(state.device)
                predicted = readout(state[torch.arange(len(pos), device=state.device), addr]).argmax(-1).cpu()
                ref = self.batch.trace[:, self.step]
                self.counts.update(recipient_readout_correct=int((predicted[self.rows] == ref[self.rows]).sum()),
                                   donor_readout_correct=int((predicted[self.donors] == ref[self.donors]).sum()),
                                   readout_different=int((predicted[self.rows] != predicted[self.donors]).sum()))
        if self.site == "prefix_slice":
            positions = torch.arange(self.position + 1, device=state.device)[None, :]
            rows, donors = rows[:, None], donors[:, None]
        else:
            positions = pos[self.rows].to(state.device)
        if self.mode == "gaussian_noise":
            original = state[rows, positions]
            noise = torch.randn(original.shape, generator=self.rng, dtype=torch.float32).to(original)
            scale = original.detach().norm(dim=-1, keepdim=True) / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            replacement = original + self.noise_scale * noise * scale
        else:
            replacement = state[donors, positions].detach()
        written = state.clone()
        written[rows, positions] = replacement
        return written
