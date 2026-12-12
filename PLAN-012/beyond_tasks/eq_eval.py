"""Paired MR evaluation. All rounds one-based, state after r, next read at r+1."""
import csv
import gzip
import json
from collections import defaultdict

import torch

from .eq_edit import Write, check_world, donor_states, plan, writes
from .run import SPLIT_SEEDS
from .model import BeyondLoop, ModelConfig
from .tasks import World


LENGTHS = (6, 12, 15, 16, 20, 24, 32, 48, 64)
EXTRA = (0, 2, 4)


def table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rollout(model, tokens, lengths, events=None, extra=4):
    _, eq = model(tokens, lengths, rounds=tokens.size(1)+extra,
                  intervention=events, return_eq=True)
    return model.readout(eq).argmax(-1).cpu(), eq


def paper_swap(model, batch, world, eq, task, clean, rng):
    """Behavioral part of Beyond v1 J.1, not attention intervention replication."""
    n = batch.tokens.size(1)
    ids = torch.arange(len(batch.tokens), device=eq.device)
    lengths = batch.lengths.to(eq.device)
    def replace(r, value):
        logits = model(batch.tokens.to(eq.device), lengths, rounds=r+1,
                       intervention={r: Write(ids, lengths, value)})
        return logits.argmax(-1).cpu()
    if task == "kg-r8-d8" and n == 20:
        for k in (11, 14):
            r = k-1
            # Within-batch derangement. Report all pairs and distinct-target subset.
            perm = torch.randperm(len(ids), generator=rng)
            donor = torch.empty_like(perm)
            donor[perm] = perm.roll(1)
            target = world.transitions[batch.trace[donor, r], batch.tokens[:, k]-world.operator_offset]
            pred = replace(r, eq[r-1, donor.to(eq.device)])
            for i in range(len(ids)):
                yield dict(i=i, mode="cross", r=r, native=int(batch.trace[i,k]), donor=int(donor[i]),
                           clean=int(clean[r,i]), prediction=int(pred[i]), cf=int(target[i]))
    elif task != "kg-r8-d8" and n == 15:
        r = 6 if task == "poly-11" else 10
        for delta in (-1, 1):
            pred = replace(r, eq[r-1+delta])
            for i in range(len(ids)):
                yield dict(i=i, mode=f"time{delta:+}", r=r, native=int(batch.trace[i,r]),
                           donor=i, clean=int(clean[r,i]), prediction=int(pred[i]), cf=None)


def probe_summary(probes):
    cells = defaultdict(list)
    for p in probes:
        key = p["split"], p["n"], p["mode"], p["r"]
        cells[key, "all"].append(p)
        if p["cf"] is not None and p["cf"] != p["native"]:
            cells[key, "distinct"].append(p)
    for ((split, n, mode, r), subset), rows in cells.items():
        yield dict(split=split, n=n, mode=mode, r=r, subset=subset, count=len(rows),
                   clean_native=sum(x["clean"] == x["native"] for x in rows),
                   swap_native=sum(x["prediction"] == x["native"] for x in rows),
                   swap_cf=sum(x["prediction"] == x["cf"] for x in rows) if mode == "cross" else None,
                   changed=sum(x["clean"] != x["prediction"] for x in rows))


def per_case(task, batch, edit, clean, donor, edited, noisy, scale):
    n = batch.tokens.size(1)
    delay = int(task != "kg-r8-d8")
    for i, r in enumerate(edit.rounds.tolist()):
        k = r-delay
        y = int(batch.answers[i])
        ref = batch.trace[i].tolist()
        cf = edit.donor.trace[i].tolist()
        yield dict(i=i, r=r, k=k, j=int(edit.positions[i]),
                   tokens=batch.tokens[i].tolist(), changed_to=int(edit.donor.tokens[i,edit.positions[i]]),
                   oracle=ref, counterfactual=cf, delta_norm=float(scale[i]),
                   native=clean[:,i].tolist(), donor=donor[:,i].tolist(),
                   edit=edited[:,i].tolist(), noise=noisy[:,i].tolist(),
                   both_readable=bool(clean[r-1,i] == ref[k] and donor[r-1,i] == cf[k]),
                   both_solved=bool(clean[n-1,i] == y and donor[n-1,i] == cf[-1]))


def summaries(cases, task, split, n):
    # No readout or endpoint filtering for the primary comparison.
    for name in ("all", "both_readable", "both_solved"):
        rows = [x for x in cases if name == "all" or x[name]]
        for mode in ("native", "edit", "noise"):
            for extra in EXTRA:
                t = n + extra
                hits = gains = losses = next_true = next_cf = returned = 0
                for x in rows:
                    y = x["oracle"][-1]
                    hit = x[mode][t-1] == y
                    original = x["native"][t-1] == y
                    hits += hit
                    gains += hit and not original
                    losses += original and not hit
                    first = x[mode][x["r"]]
                    next_true += first == x["oracle"][x["k"]+1]
                    follows = first == x["counterfactual"][x["k"]+1]
                    next_cf += follows
                    returned += follows and hit
                yield dict(task=task, split=split, n=n, subset=name, mode=mode, extra=extra,
                           total=len(cases), count=len(rows), correct=hits,
                           accuracy=hits/len(rows) if rows else None,
                           gain=gains, loss=losses, next_native=next_true, next_cf=next_cf,
                           cf_then_original_final=returned)


@torch.no_grad()
def evaluate(model, world, task, out, *, lengths=LENGTHS, batches=8, batch_size=32):
    model.eval()
    check_world(world)
    device = next(model.parameters()).device
    out.mkdir(parents=True, exist_ok=True)
    summary, trajectory, probes = [], [], []
    with gzip.open(out/"cases.jsonl.gz", "wt", encoding="utf8") as raw:
        for split, base in SPLIT_SEEDS.items():
            for n in lengths:
                data, edits, noise, pairs = [torch.Generator().manual_seed(base+n+offset)
                                             for offset in (0, 100000, 200000, 300000)]
                cases = []
                for b in range(batches):
                    q = world.sample(torch.full((batch_size,), n), data)
                    tokens, lens = q.tokens.to(device), q.lengths.to(device)
                    clean, eq = rollout(model, tokens, lens)
                    for p in paper_swap(model, q, world, eq, task, clean, pairs):
                        probes.append(dict(task=task, split=split, n=n, batch=b, **p))
                    edit = plan(world, q, edits, 1.)
                    values, donor_eq = donor_states(model, edit, device, n+4)
                    donor = model.readout(donor_eq).argmax(-1).cpu()
                    slots = eq[(edit.rounds-1).to(device), torch.arange(batch_size, device=device)]
                    scale = (values-slots).norm(dim=-1, keepdim=True)
                    direction = torch.randn(slots.shape, generator=noise).to(device)
                    noisy_values = slots + torch.nn.functional.normalize(direction, dim=-1) * scale
                    edited, _ = rollout(model, tokens, lens, writes(edit, values))
                    noisy, _ = rollout(model, tokens, lens, writes(edit, noisy_values))
                    for row in per_case(task, q, edit, clean, donor, edited, noisy, scale.flatten().cpu()):
                        row.update(batch=b, split=split, n=n)
                        cases.append(row)
                        raw.write(json.dumps(row, allow_nan=False)+"\n")
                summary.extend(summaries(cases, task, split, n))
                for r in range(1, n+5):
                    trajectory.append(dict(split=split, n=n, r=r, count=len(cases),
                        aligned_r=sum(x["native"][r-1] == x["oracle"][min(r,n-1)] for x in cases),
                        aligned_r_minus_1=sum(x["native"][r-1] == x["oracle"][min(r-1,n-1)] for x in cases),
                        final=sum(x["native"][r-1] == x["oracle"][-1] for x in cases)))
    table(out/"metrics.csv", summary)
    table(out/"clean-rounds.csv", trajectory)
    if probes:
        table(out/"j1.csv", probes)
        table(out/"j1-summary.csv", list(probe_summary(probes)))
    return summary


def load(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    world = World(**saved["world"])
    model = BeyondLoop(world.symbols, ModelConfig(**saved["config"])).to(device)
    model.load_state_dict(saved["model"])
    return saved, world, model


def paired(cpath, dpath, out):
    """C and D predictions on identical examples. Also retain the common readable subset."""
    totals = defaultdict(lambda: [0, 0, 0, 0, 0])
    with gzip.open(cpath, "rt") as c, gzip.open(dpath, "rt") as d:
        for a, b in zip(c, d, strict=True):
            left, right = json.loads(a), json.loads(b)
            keys = ("n", "split", "batch", "i", "tokens", "r", "k", "j", "changed_to", "oracle", "counterfactual")
            if any(left[k] != right[k] for k in keys):
                raise ValueError("Unpaired evaluation cases")
            for subset in ("all", "both_readable", "both_solved"):
                if subset != "all" and not (left[subset] and right[subset]):
                    continue
                for mode in ("native", "edit", "noise"):
                    for extra in EXTRA:
                        n = left["n"]
                        cell = totals[left["split"], n, subset, mode, extra]
                        c_ok, d_ok = (x[mode][n+extra-1] == x["oracle"][-1] for x in (left,right))
                        for i, value in enumerate((1, c_ok, d_ok, d_ok and not c_ok, c_ok and not d_ok)):
                            cell[i] += value
    rows = [dict(split=s, n=n, subset=sub, mode=m, extra=e, count=num, C=c, D=d, gained=g, lost=l,
                 delta_pp=100*(d-c)/num) for (s,n,sub,m,e),(num,c,d,g,l) in totals.items()]
    table(out/"paired.csv", rows)
    return rows
