"""PLAN-012 MR. Single-operation counterfactuals on permutation tasks."""
from collections import Counter
from dataclasses import dataclass

import torch

from .tasks import Batch


TASKS = ("fsc-s16-f8-a100", "poly-11", "kg-r8-d8")
SEEDS = (17, 18, 19)


def check_world(world):
    states, ops = world.transitions.shape
    if (not torch.equal(world.allowed.sort(1).values, torch.arange(ops).expand(states, ops))
            or not torch.equal(world.transitions.sort(0).values, torch.arange(states)[:, None].expand(-1, ops))):
        raise ValueError("EQ edit requires full operation coverage and bijections.")


@dataclass
class Edit:
    rows: torch.Tensor
    rounds: torch.Tensor  # one-based, after the receiver write
    positions: torch.Tensor  # token j implements transition j
    donor: Batch


def plan(world, batch, rng, probability):
    """CPU RNG independent of data. For r=2..n-2, change one operation j<=r-1.
    Sample j uniformly over positions with a distinct successor, then a legal edit.
    A zero residue in Poly can make every multiplier equivalent at a position.
    """
    rows = ((batch.lengths >= 4) & (torch.rand(len(batch.lengths), generator=rng) < probability)).nonzero().flatten()
    if not len(rows):
        return None
    lengths = batch.lengths[rows]
    rounds = 2 + (torch.rand(len(rows), generator=rng) * (lengths - 3)).long()
    tokens, original = batch.tokens[rows], batch.trace[rows]
    i = torch.arange(len(rows))
    positions = torch.arange(1, tokens.size(1))
    possible = world.transitions[original[:, :-1].clamp_min(0)] != original[:, 1:, None]
    valid = (positions < rounds[:, None]) & possible.any(-1)
    if not valid.any(1).all():
        raise ValueError("Selected prefix has no state-changing operation")
    j = torch.rand(valid.shape, generator=rng).masked_fill_(~valid, -1).argmax(1)
    options = possible[i, j]
    op = torch.rand(options.shape, generator=rng).masked_fill_(~options, -1).argmax(1)
    tokens[i, j+1] = op + world.operator_offset
    # Replay the edited trajectory. The source batch is never mutated.
    trace = original.clone()
    for p in range(1, tokens.size(1)):
        real = p < lengths
        prev = trace[:, p-1].clamp_min(0)
        rel = torch.where(real, tokens[:, p] - world.operator_offset, 0)
        trace[:, p] = torch.where(real, world.transitions[prev, rel], -1)
    for k in (rounds - 1, rounds, lengths - 1):
        if (trace[i, k] == original[i, k]).any():
            raise ValueError("Counterfactual merged or was unchanged")
    return Edit(rows, rounds, j+1, Batch(tokens, lengths, trace))


@dataclass
class Write:
    rows: torch.Tensor
    eq: torch.Tensor
    values: torch.Tensor
    previous: torch.Tensor = None

    def apply(self, state, active, readout):
        self.previous = state[self.rows, self.eq].detach()
        changed = state.clone()
        changed[self.rows, self.eq] = self.values.detach()
        return changed


def writes(edit, values):
    """values in edit row order. One boundary per selected example."""
    result = {}
    for r in edit.rounds.unique().tolist():
        ids = (edit.rounds == r).nonzero().flatten()
        result[r] = Write(edit.rows[ids].to(values.device),
                          edit.donor.lengths[ids].to(values.device), values[ids.to(values.device)])
    return result


@torch.no_grad()
def donor_states(model, edit, device, passes=None):
    # Every donor gets its full input, including the unchanged suffix.
    # Stop the whole donor batch at its latest requested write during training.
    d = edit.donor
    _, eq = model(d.tokens.to(device), d.lengths.to(device),
                  rounds=passes or int(edit.rounds.max()), return_eq=True)
    values = eq[edit.rounds.to(device)-1, torch.arange(len(edit.rows), device=device)]
    return values, eq


@torch.no_grad()
def log_edit(log, step, model, batch, edit, events, task):
    window = (step-1)//100*100+1
    n = len(batch.lengths)
    total = Counter(examples=n, eligible=int((batch.lengths >= 4).sum()),
                    batches=1, clean_batches=int(edit is None), applied=0)
    if edit is not None:
        # One host transfer for the native readouts, never used for eligibility.
        order = torch.argsort(edit.rounds, stable=True)
        before = torch.cat([e.previous for e in events.values()])
        after = torch.cat([e.values for e in events.values()])
        old, new = model.readout(torch.cat((before, after))).argmax(-1).cpu().chunk(2)
        k = edit.rounds[order] - int(task != "kg-r8-d8")
        rows = edit.rows[order]
        correct = old == batch.trace[rows, k]
        donor_correct = new == edit.donor.trace[order, k]
        total.update(donor_padded_rounds=len(rows) * int(edit.rounds.max()))
        for r, rem, ok, dok, diff in zip(edit.rounds[order].tolist(),
                                        (batch.lengths[rows]-edit.rounds[order]).tolist(),
                                        correct.tolist(), donor_correct.tolist(), (old != new).tolist()):
            counts = dict(applied=1, remaining_rounds_sum=rem, donor_rounds_sum=r,
                          recipient_readout_correct=int(ok), donor_readout_correct=int(dok),
                          readout_different=int(diff), both_readouts_correct=int(ok and dok))
            total.update(counts)
            log.rounds[r].update(counts)
    log.total.update(total)
    log.windows[window].update(total)
