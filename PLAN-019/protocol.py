"""PLAN-019 paired training. CPU randomness depends only on seed, step and stream."""
from dataclasses import dataclass
from functools import lru_cache

import torch
from torch.nn import functional as F

import first_six as base
from beyond_tasks import make_world
from beyond_tasks.model import BeyondLoop, ModelConfig

GROUPS = tuple(f"F{i}" for i in range(1, 14)) + ("P1", "K1")
ALL = tuple(f"{g}-{seed}" for g in GROUPS for seed in (17, 18, 19))
REMAINING = tuple(c for c in ALL if c not in base.CASES)
FSC = "fsc-s16-f8-a100"
VERSION = "plan019-paired-v1"


@lru_cache(None)
def world(task):
    if task == FSC:
        return base.WORLD
    if task not in ("poly-11", "kg-r8-d8"):
        raise ValueError(task)
    if task == "poly-11":
        from beyond_tasks.author_sources import data_root
        from author_c.prepare import PAL_FILES, blob_id
        for name, sha in PAL_FILES.items():
            if name.endswith(".py") and blob_id(data_root()/"pal"/name) != sha:
                raise ValueError(f"PAL source mismatch: {name}")
    return make_world(task, seed=42, source="authors")


def recipe(case):
    if case not in ALL:
        raise ValueError(case)
    g, seed = case.split("-")
    task = {"P1": "poly-11", "K1": "kg-r8-d8"}.get(g, FSC)
    cap = 24 if g in ("F5", "F6", "F7", "F8") else 12
    lam = cap // 2 + 1 if g in ("F3", "F4", "F7", "F8") else None
    inject = g in ("F2", "F4", "F6", "F8", "F11", "F13")
    hold = g in ("F10", "F11")
    return dict(version=VERSION, case=case, seed=int(seed), task=task, cap=cap,
                poisson=lam, clip=[2, cap+2] if lam else None, curriculum=g != "F9",
                arch=vars(ModelConfig(heads=8 if g=="F12" else 2)), input_once=True,
                zero_residual_projections=True, world_seed=42,
                updates=base.STEPS, batch=base.BATCH, lr=1e-4, constant_steps=10000,
                wd=0.01, grad_clip=1., inject=inject, noise=g=="F13",
                start_inject=30001, question_prob=.25, fraction=.25, init_prob=.5,
                hold=hold, hold_range=[2,12], hold_weight=.5 if hold else 0.)


def full_spec(case):
    spec = recipe(case)
    w = world(spec["task"])
    return dict(spec, transitions=w.transitions.tolist(), allowed=w.allowed.tolist(),
                operator_offset=w.operator_offset, source=w.source)


def cap_at(spec, step):
    return base.cap_at(step, spec["cap"]) if spec["curriculum"] else spec["cap"]


def stream(spec, step, channel):
    return spec["seed"]*1_000_000 + step + channel*100_000_000


def draw(spec, step):
    # Reuse the exact original sampler for every paired FSC arm.
    if spec["task"] == FSC and spec["curriculum"]:
        return base.draw(spec, step)
    rng = base.generator(stream(spec, step, 0))
    lengths = torch.randint(2, cap_at(spec, step)+1, (base.BATCH,), generator=rng)
    return world(spec["task"]).sample(lengths, rng), None


def holding(spec, step):
    if not spec["hold"]:
        return 0
    lo, hi = spec["hold_range"]
    return int(torch.randint(lo, hi+1, (), generator=base.generator(stream(spec, step, 2))))


class OtherTask(base.SingleInput):
    """Same single-input forward as FSC, with a task-specific vocabulary."""
    def __init__(self, symbols, cfg):
        BeyondLoop.__init__(self, symbols, cfg)
        for block in self.blocks:
            for layer in (block.proj, block.mlp[-1]):
                torch.nn.init.zeros_(layer.weight)
                torch.nn.init.zeros_(layer.bias)


def create(spec, device):
    w = world(spec["task"])
    torch.manual_seed(spec["seed"])
    cfg = ModelConfig(**spec["arch"])
    model = base.SingleInput(cfg) if spec["task"] == FSC else OtherTask(w.symbols, cfg)
    return model.to(device)


@dataclass
class Edit:
    rows: torch.Tensor
    tokens: torch.Tensor
    changed: torch.Tensor  # 0 = initial state, otherwise the edited operation index
    rounds: torch.Tensor  # one-based
    sites: torch.Tensor   # [selected samples, padded sequence including EQ]
    noise_seed: int


def plan_edit(spec, step, batch, budget):
    if not spec["inject"] or step < spec["start_inject"]:
        return None
    assert spec["task"] == FSC
    rng = base.generator(stream(spec, step, 3))
    chosen = torch.rand(len(batch.lengths), generator=rng) < spec["question_prob"]
    rows = chosen.nonzero().flatten()
    b = len(rows)
    if not b:
        return None
    n = batch.lengths[rows]
    t = n if budget is None else torch.full_like(n, budget)
    if (t < 2).any():
        raise ValueError("Intervention needs at least two rounds")
    rounds = 1 + (torch.rand(b, generator=rng)*(t-1)).long()
    x = batch.tokens[rows].clone()
    s = batch.trace[rows]
    table = base.WORLD.transitions
    init = torch.rand(b, generator=rng) < spec["init_prob"]
    # Uniform among positions admitting an alternative with a different successor.
    options = table[s[:, :-1].clamp_min(0)] != s[:, 1:, None]
    valid = (torch.arange(1, x.size(1)) < n[:, None]) & options.any(-1)
    if not valid.any(1).all():
        raise ValueError("Unexpected FSC table without an alternative operation")
    d = 1 + torch.rand(valid.shape, generator=rng).masked_fill(~valid,-1).argmax(1)
    ix = torch.arange(b)
    alternatives = options[ix, d-1]
    op = torch.rand(alternatives.shape, generator=rng).masked_fill(~alternatives,-1).argmax(1)
    changed = torch.where(init, 0, d)
    new_start = (x[:, 0] + torch.randint(1, 16, (b,), generator=rng)) % 16
    x[ix, changed] = torch.where(init, new_start, op+16)
    # Verify the exact successor at the first difference. Every suffix map is bijective.
    new_state = torch.where(init, x[:, 0], table[s[ix,d-1],op])
    if (new_state == s[ix,changed]).any():
        raise ValueError("Donor did not alter the algorithm state")
    pos = torch.arange(x.size(1)+1)
    allowed = (pos > changed[:,None]) & (pos <= n[:,None])
    count = ((n-changed)*spec["fraction"]).ceil().long()
    rank = torch.rand(allowed.shape, generator=rng).masked_fill(~allowed,2).argsort(1).argsort(1)
    sites = rank < count[:,None]
    return Edit(rows, x, changed, rounds, sites, stream(spec, step, 4))


def substitute(original, donor, mask, noise=None):
    delta = donor.detach() - original.detach()
    value = donor.detach()
    if noise is not None:
        value = original.detach() + F.normalize(noise.detach(), dim=-1)*delta.norm(dim=-1, keepdim=True)
    return torch.where(mask[...,None], value, original), (value-original.detach()).norm(dim=-1)


def rollout(model, batch, budget, k, edit, noise=False):
    """Only the selected samples run a donor branch. Never patch after T-1."""
    device = model.embedding.weight.device
    n = batch.lengths.to(device)
    t = n if budget is None else torch.full_like(n, budget)
    end = (batch.tokens.shape[1] if budget is None else budget) + k
    x = batch.tokens.to(device)
    if edit is None and not k:
        return model(x, n, budget), None, None
    h = model.start(x, n)
    rows = torch.arange(len(n), device=device)
    terminal = torch.zeros_like(h[:,0])
    follow = []
    if edit is not None:
        selected = edit.rows.to(device)
        with torch.no_grad():
            alt = model.start(edit.tokens.to(device), n[selected])
        sites = edit.sites.to(device)
        last = int(edit.rounds.max())
        by_round = {r:(edit.rounds==r).nonzero().flatten().to(device)
                    for r in edit.rounds.unique().tolist()}
        norms = h.new_zeros(sites.shape)
        eps = None
        if noise:
            eps = torch.randn(alt.shape, generator=base.generator(edit.noise_seed)).to(device)
    for r in range(1,end+1):
        new = model.advance(h)
        h = new if budget is not None else torch.where((t+k>=r)[:,None,None],new,h)
        if edit is not None and r<=last:
            with torch.no_grad():
                alt = model.advance(alt)
            if r in by_round:
                i = by_round[r]
                target = selected[i]
                updated, dist = substitute(h[target], alt[i], sites[i],
                                           None if eps is None else eps[i])
                h = h.index_copy(0, target, updated)
                norms[i] = dist * sites[i]
        eq = h[rows,n]
        terminal = torch.where((t==r)[:,None],eq,terminal)
        if k:
            follow.append(eq)
    post = None
    if k:
        series = torch.stack(follow,dim=1)
        post = model.readout(series[rows[:,None],t[:,None]+torch.arange(k,device=device)])
    return model.readout(terminal), post, norms if edit is not None else None


def objective(logits, post, y, weight):
    if post is None:
        assert weight == 0
        loss = F.cross_entropy(logits,y)
        return loss, loss.detach(), None
    first = F.cross_entropy(logits, y, reduction="none")
    later = F.cross_entropy(post.transpose(1,2), y[:,None].expand(-1,post.size(1)),
                            reduction="none").mean(1)
    return ((1-weight)*first + weight*later).mean(), first.mean().detach(), later.mean().detach()
