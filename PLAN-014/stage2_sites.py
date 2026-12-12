"""PLAN-014 S2-D01. Sample by oracle values, never by model success."""
from dataclasses import dataclass

import numpy as np


AMPLITUDES = (1, 2, 5)


@dataclass(frozen=True)
class Site:
    t: int
    target: int
    donor: int
    delta: int
    phase: str
    available: str
    truth: int
    final: int


def sample(distance, source, rounds, rng, *, phase=None):
    """Unpadded [0..H, nodes], -1 denotes unreachable. One draw per graph.

    Sample phase, magnitude, sign, time, ordered pair, in that order.
    Stable extensions have identical candidate pairs but distinct legal times.
    """
    H = len(distance) - 1
    if rounds <= H:
        raise ValueError("Need at least one boundary at or after H")
    d = distance[1:].astype(np.int64, copy=True)
    d[:, source] = -1
    differences = d[:, None, :] - d[:, :, None]
    valid = (d[:, None, :] >= 0) & (d[:, :, None] >= 0)
    possible = {a: (valid & (differences == a)).any(axis=(1,2)) for a in AMPLITUDES}
    choices = {"active": [a for a,p in possible.items() if p[:-1].any()],
               "stable": [a for a,p in possible.items() if p[-1]]}
    phases = [p for p, vals in choices.items() if vals and phase in (None, p)]
    if not phases:
        return None
    phase = rng.choice(phases)
    amp = rng.choice(choices[phase])
    delta = rng.choice((-amp, amp))
    if phase == "stable":
        t = rng.randrange(H, rounds)
    else:
        t = 1 + int(rng.choice(np.flatnonzero(possible[amp][:-1])))
    k = min(t,H)-1
    pairs = np.argwhere(valid[k] & (differences[k] == delta))
    v, u = map(int, rng.choice(pairs))
    avail = "/".join("".join(map(str, choices[p])) for p in ("active","stable"))
    return Site(t, v, u, delta, phase, avail, int(d[k,v]), int(d[-1,v]))


def exact_effect(ex, site, rounds, *, overrides=None):
    """One-hop reference on clean labels, not a physical lower bound for the model."""
    n = len(ex.neighbors)
    node = np.arange(n) != ex.source
    incoming = ex.neighbors
    bit = 1 << np.arange(incoming.shape[1])
    d = ex.distance[min(site.t,ex.depth)].astype(np.int64)
    if overrides is None:
        d[site.target] = d[site.donor]
    else:
        for index, value in overrides.items():
            d[index] = value
    inf = 10**8
    for t in range(site.t+1, rounds+1):
        prior = d[incoming]
        candidates = np.where((incoming >= 0) & (prior >= 0), prior + ex.weights, inf)
        d = candidates.min(1)
        d[d == inf] = -1
        d[ex.source] = ex.base
        parents = ((candidates == d[:, None]) * bit).sum(1)
        k = min(t, ex.depth)
        truth = ex.distance[k]
        wrong = (d != truth) & node
        reachable = (truth >= 0) & node
        yield dict(R=t-site.t, eligible=int(reachable.sum()), distance=int(wrong.sum()),
                   reach=int(((d >= 0) != (truth >= 0)).sum()),
                   parents=int(((parents != ex.parent_bits[k]) & reachable).sum()),
                   target=int(wrong[site.target]), downstream=int(wrong.sum()-wrong[site.target]),
                   outside=int(wrong.sum()-sum(wrong[i] for i in overrides)) if overrides else
                           int(wrong.sum()-wrong[site.target]))
