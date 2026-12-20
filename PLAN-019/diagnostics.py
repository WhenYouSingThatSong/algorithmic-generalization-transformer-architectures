"""FSC frozen diagnostics. r is one-based, tensor positions 0..n with EQ at n."""
import math

import numpy as np
import torch

from first_six import WORLD, generator
from beyond_tasks.tasks import Batch


def questions(n, count, stream):
    return WORLD.sample(torch.full((count,), n), generator(stream*10000+n))


def budget_weights(spec, n):
    """Exact distribution after clamping. Include n even for dynamic groups."""
    lam = spec["poisson"]
    if lam is None:
        return {n: 1.0}
    lo, hi = spec["clip"]
    w = {t: 0. for t in range(lo, hi+1)}
    p = math.exp(-lam)
    for k in range(hi):
        w[max(k, lo)] += p
        p *= lam/(k+1)
    w[hi] = 1 - sum(w.values())
    return w


def relation(t, n):
    return "short" if t<n else ("equal" if t==n else "long")


def donor(batch, kind):
    """Uniformly pick a state-changing operation site, or change only initial state."""
    x = batch.tokens.clone()
    b, n = x.shape
    rows = torch.arange(b)
    rng = generator(1910000+n)
    if kind == "init":
        d = torch.zeros(b, dtype=torch.long)
        x[:, 0] = (x[:, 0]+torch.randint(1, 16, (b,), generator=rng)) % 16
    elif kind == "op":
        candidates = WORLD.transitions[batch.trace[:, :-1]] != batch.trace[:, 1:, None]
        allowed = candidates.any(-1)
        if not allowed.any(1).all():
            raise ValueError("No valid operation donor")
        d = 1 + torch.rand(allowed.shape, generator=rng).masked_fill(~allowed, -1).argmax(1)
        valid = candidates[rows, d-1]
        x[rows, d] = 16 + torch.rand(valid.shape, generator=rng).masked_fill(~valid, -1).argmax(1)
    else:
        raise ValueError(kind)
    y = torch.empty_like(x)
    y[:, 0] = x[:, 0]
    for j in range(1, n):
        y[:, j] = WORLD.transitions[y[:, j-1], x[:, j]-16]
    if not torch.equal(y != batch.trace, torch.arange(n)[None, :] >= d[:, None]):
        raise ValueError("Invalid divergence or reconvergence")
    return Batch(x, batch.lengths, y), d


def masks(d, n, r):
    """Nested fractions per episode. These are diagnostic doses, not training defaults."""
    pos = torch.arange(n+1)
    allowed = pos[None, :] > d[:, None]
    order = torch.rand(allowed.shape, generator=generator(20190000+n*100+r))
    rank = order.masked_fill(~allowed, 2).argsort(1).argsort(1)
    yield "self", (rank == 0)
    yield "eq", (pos == n).expand(len(d), -1)
    # Invalid single-op or r+1 candidates are marked, never silently changed to EQ.
    op = allowed & (pos < n)
    yield "single_op", op & (order.masked_fill(~op, 2).argmin(1)[:, None] == pos)
    yield "r_plus_1", op & (pos == r+1)
    for pct in (10, 25, 50):
        k = ((n-d)*pct+99)//100
        m = rank < k[:, None]
        yield f"scatter{pct}", m
        yield f"noise{pct}", m
        if pct == 25:
            yield "tail25", pos[None, :] > n-k[:, None]
    yield "suffix", allowed
    yield "whole_control", torch.ones_like(allowed)


def patch(h, alt, mask, mode, direction):
    if mode == "self":
        alt = h
    elif mode.startswith("noise"):
        alt = h.detach() + direction.detach() * (alt-h).detach().norm(dim=-1, keepdim=True)
    return torch.where(mask[:, :, None], alt.detach(), h)


def follow(p, a, b):
    """When original and donor agree we cannot identify which path is followed."""
    distinct = a != b
    return distinct, distinct & (p == a), distinct & (p == b), distinct & (p != a) & (p != b)


def clean_curves(predictions, truth):
    """[round, question] exact-answer events. Continuing errors are not new losses."""
    ok = predictions == truth[None, :]
    seen = np.maximum.accumulate(ok, axis=0)
    prev = np.vstack((np.zeros_like(ok[:1]), ok[:-1]))
    earlier = np.vstack((np.zeros_like(ok[:1]), seen[:-1]))
    lost = prev & ~ok
    return dict(correct=ok, first=ok & ~earlier, seen=seen, lost=lost,
                ever_lost=np.maximum.accumulate(lost, axis=0), lost_risk=prev,
                regained=ok & ~prev & earlier, regain_risk=~prev & earlier,
                sustained=np.minimum.accumulate(ok[::-1], axis=0)[::-1])


def ridge(x, y, z):
    """PLAN-015-style offline linear readout, stats fitted only on probe fit rows."""
    x, z = x.astype(np.float64), z.astype(np.float64)
    mean, std = x.mean(0), x.std(0).clip(min=1e-5)
    a, b = [np.clip((v-mean)/std, -12, 12) for v in (x, z)]
    bias = y.mean(0)
    weights = np.linalg.solve(a.T@a+np.eye(a.shape[1])*(len(x)*0.1), a.T@(y-bias))
    return b@weights+bias


def probe_batch(n, fit, test):
    # Deliberately disjoint questions. Avoid tiny spaces where uniqueness is impossible.
    if fit+test > 16*8**(n-1):
        raise ValueError("Probe split too large")
    q = questions(n, (fit+test)*3, 3190)
    ids = {}
    for i, tokens in enumerate(q.tokens.tolist()):
        ids.setdefault(tuple(tokens), i)
        if len(ids) == fit+test:
            break
    if len(ids) < fit+test:
        raise ValueError("Not enough unique probe questions")
    idx = list(ids.values())
    return Batch(q.tokens[idx], q.lengths[idx], q.trace[idx])


@torch.no_grad()
def probes(model, device, n, path, fit=512, test=256):
    q = probe_batch(n, fit, test)
    mid = n//2
    labels = {"init": q.tokens[:, 0], "op1": q.tokens[:, 1]-16,
              "s1": q.trace[:, 1], "s_mid": q.trace[:, mid], "final": q.answers}
    targets = np.concatenate([np.eye(16)[y.numpy()] for y in labels.values()], 1)
    np.savez_compressed(path/f"probe-{n}.npz", x=q.tokens.numpy(), trace=q.trace.numpy(), fit=fit)
    h = model.start(q.tokens.to(device), q.lengths.to(device))
    for r in range(1, 2*n+1):
        h = model.advance(h)
        if r not in {1, 2, mid, n, n+2, 2*n}:
            continue
        for pos in sorted({0, 1, mid, mid+1, n}):
            x = h[:, pos].cpu().numpy()
            scores = ridge(x[:fit], targets[:fit], x[fit:])
            for j, (name, target) in enumerate(labels.items()):
                y = target.numpy()
                classes = 8 if name=="op1" else 16
                p = scores[:, j*16:j*16+classes].argmax(1)
                majority = np.bincount(y[:fit], minlength=classes).argmax()
                yield dict(n=n, r=r, position=pos, field=name, train=fit, count=test,
                           hits=int((p==y[fit:]).sum()), majority_hits=int((y[fit:]==majority).sum()),
                           shuffled_hits=int((p==np.roll(y[fit:], 1)).sum()))
