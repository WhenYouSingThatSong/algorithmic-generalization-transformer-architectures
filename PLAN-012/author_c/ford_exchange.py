"""One CLRS hidden-state exchange, selected from the reference hints on CPU."""
from dataclasses import dataclass

import torch


@dataclass
class FordExchange:
    after_round: int
    rows: torch.Tensor
    donors: torch.Tensor
    slots: torch.Tensor
    recipient_parent: torch.Tensor
    donor_parent: torch.Tensor
    counts: dict

    @classmethod
    def plan(cls, batch, rounds, probability, rng):
        b, n = batch["weights"].shape[:2]
        if b < 2 or n < 2 or rounds < 2 or not 0 <= probability <= 1:
            raise ValueError("Ford exchange needs two graphs, nodes and rounds, and a probability in [0,1].")
        boundary = int(torch.randint(1, rounds, (), generator=rng))
        rows = torch.arange(b)
        source = batch["source"].long()
        # Uniformly choose one non-source slot per recipient. The donor uses that same index.
        slots = torch.randint(n - 1, (b,), generator=rng)
        slots += (slots >= source).long()
        tick = batch["lengths"].long().sub(1).clamp(max=boundary)
        reached = batch["reached"][rows, tick]
        dist = batch["d"][rows, tick]
        own_reach = reached[rows, slots]
        own_dist = dist[rows, slots]
        donor_reach = reached[:, slots].T
        donor_dist = dist[:, slots].T
        options = (own_reach[:, None] != donor_reach) | (
            own_reach[:, None] & donor_reach & (own_dist[:, None] != donor_dist))
        options &= (slots[:, None] != source[None, :]) & ~torch.eye(b, dtype=torch.bool)
        available = options.any(1)
        requested = torch.rand(b, generator=rng) < probability
        chosen = rows[requested & available]
        donors = torch.rand((b, b), generator=rng).masked_fill(~options, -1).argmax(1)[chosen]
        s = slots[chosen]
        both_reached = own_reach[chosen] & donor_reach[chosen, donors]
        inserted_dist = donor_dist[chosen, donors]
        current_dist = own_dist[chosen]
        final_tick = batch["lengths"][chosen].long() - 1
        final_dist = batch["d"][chosen, final_tick, s]
        above = int((both_reached & (inserted_dist > current_dist)).sum())
        below = int((both_reached & (inserted_dist < current_dist)).sum())
        applied = len(chosen)
        counts = dict(examples=b, active=b, requested=int(requested.sum()), available=int(available.sum()),
                      applied=applied, applied_slots=applied, reach_changed=applied-above-below,
                      finite_distance_changed=above+below, finite_above_current=above, finite_below_current=below,
                      finite_below_final=int((both_reached & (inserted_dist < final_dist)).sum()),
                      remaining_rounds_sum=applied*(rounds-boundary),
                      at_or_after_last_hint=int((boundary >= batch["lengths"][chosen].long()-1).sum()))
        parent = batch["pi"][rows, tick]
        return cls(boundary, chosen, donors, s, parent[chosen, s], parent[donors, s], counts)

    def apply(self, state, pointer_logits):
        if not len(self.rows):
            return state
        r, d, s = (x.to(state.device) for x in (self.rows, self.donors, self.slots))
        with torch.no_grad():
            self.counts["recipient_pointer_correct"] = int((pointer_logits[r, s].argmax(-1).cpu() == self.recipient_parent).sum())
            self.counts["donor_pointer_correct"] = int((pointer_logits[d, s].argmax(-1).cpu() == self.donor_parent).sum())
        carry = state.clone()
        carry[r, s] = state[d, s].detach()
        return carry
