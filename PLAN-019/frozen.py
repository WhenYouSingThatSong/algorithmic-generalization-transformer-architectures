"""Offline validation only. No optimizer, no official test split."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from first_six import CASES, digest, generator, recipe, restore, write_json
from diagnostics import (budget_weights, clean_curves, donor, follow, masks,
                         patch, probes, questions, relation)


def table(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        head = None
        for row in rows:
            if head is None:
                head = csv.DictWriter(f, fieldnames=list(row))
                head.writeheader()
            head.writerow(row)
        if head is None:
            raise RuntimeError(f"Empty output: {path}")


def trajectory(model, q, device, horizon, *, store=False, copies=1):
    size = len(q.lengths)
    # Match the joint replay batch shape to keep control comparisons exact.
    h = model.start(q.tokens.to(device), q.lengths.to(device)).repeat(copies,1,1)
    logits, changes, states = [], [], []
    for _ in range(horizon):
        prev, h = h, model.advance(h)
        logits.append(model.readout(h[:, -1])[:size])
        # EQ vs the input positions, which are all real in these single-length batches.
        cos = F.cosine_similarity(prev[:size], h[:size], dim=-1)
        changes.append(torch.stack((cos[:, -1], cos[:, :-1].mean(1)), -1))
        if store:
            states.append(h[:size].clone())
    scores = torch.stack(logits)
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Nonfinite clean/alternate logits")
    return scores, torch.stack(changes), states


def expected(hits, weights, n, rows):
    for group in ("all", "short", "equal", "long"):
        selection = [(t, w) for t, w in weights.items() if group in ("all", relation(t,n))]
        mass = sum(w for t, w in selection)
        if not mass:
            continue
        correct = sum(w*hits[t-1] for t,w in selection)
        yield dict(n=n, budget=group, count=rows, mass=mass,
                   expected_hits=correct, accuracy=correct/(mass*rows))


def clean(model, device, spec, path, n, count):
    q = questions(n, count, 4190)
    weights = budget_weights(spec,n)
    end = max(3*n, n+12, 26+10)  # identical censoring horizon across all four cells
    scores, cosine, _ = trajectory(model, q, device, end)
    truth = q.answers.to(device)
    p = scores.argmax(-1).cpu().numpy()
    true_scores = scores[:, torch.arange(count,device=device), truth]
    scores[:, torch.arange(count,device=device), truth] = -torch.inf
    margin = (true_scores-scores.amax(-1)).cpu().numpy()
    cosine = cosine.cpu().numpy()
    events = clean_curves(p, q.answers.numpy())
    hits = events["correct"].sum(1)
    np.savez_compressed(path/f"clean-{n}.npz", tokens=q.tokens.numpy(), trace=q.trace.numpy(),
                        pred=p, margin=margin, cosine=cosine)
    rows = [dict(n=n, t=t, count=count, budget_mass=weights.get(t, 0.), relation=relation(t,n),
                 margin=margin[t-1].mean(), cos_eq=cosine[t-1,:,0].mean(),
                 cos_inputs=cosine[t-1,:,1].mean(),
                 **{k:int(v[t-1].sum()) for k,v in events.items()}) for t in range(1,end+1)]
    return rows, list(expected(hits, weights, n, count))


def compare_paths(pred, base, alt, y, z, r, eligible, weights, n):
    # Arrays are indexed by absolute round minus one. Report counts, not mean of rates.
    distinct, original, follows, other = follow(pred, base, alt)
    changed = pred != base
    good = pred == y
    clean_good = base == y
    at_next = dict(flip=changed[r], distinguishable=distinct[r], original_read=original[r],
                   donor_read=follows[r], other_read=other[r],
                   donor_two=follows[r] & follows[r+1], distinct_two=distinct[r] & distinct[r+1])
    counts = lambda cols: {k:int((a & eligible).sum()) for k,a in cols.items()}
    common = counts(at_next)
    for t in sorted(set(weights) | {n}):
        if t<=r:
            continue
        i = t-1
        yield dict(t=t, relation=relation(t,n), budget_mass=weights.get(t,0.),
                   remaining=t-r, **common,
                   **counts(dict(clean_ok=clean_good[i], alt_ok=alt[i]==z,
                                 correct=good[i], donor_answer=pred[i]==z,
                                 harmed=clean_good[i] & ~good[i], helped=~clean_good[i] & good[i],
                                 correct_plus10=good[i+10], clean_plus10=clean_good[i+10],
                                 harmed_then_correct=clean_good[i] & ~good[i] & good[i+10],
                                 harmed_plus10=clean_good[i+10] & ~good[i+10],
                                 wrong_to_right=~good[i] & good[i+10],
                                 right_to_wrong=good[i] & ~good[i+10],
                                 donor_plus10=pred[i+10]==z)))


def strata(raw, r, n, kind):
    """One row per site and mask, not per budget. T=n comparisons require r<n."""
    alt, base, d = raw["alt"], raw["base"], raw["edit"]
    selected, pred = raw[f"mask_{r}"], raw[f"pred_{r}"]
    for k, mode in enumerate(raw["modes"]):
        for i, edit in enumerate(d):
            m = selected[k,i]
            target = raw["trace"][i,-1]
            can_tell = base[r,i] != alt[r,i]
            yield dict(n=n, donor=kind, index=i, edit=edit, candidates=n-edit,
                       only_eq_candidate=int(n-edit==1), r=r, mode=mode, sites=m.sum(),
                       eq=int(m[n]), positions=" ".join(map(str, np.flatnonzero(m))),
                       changed_sites=(raw[f"delta_{r}"][k,i]>0).sum(),
                       distinguishable=int(can_tell), donor_next=int(can_tell and pred[1,k,i]==alt[r,i]),
                       next_flip=int(pred[1,k,i]!=base[r,i]),
                       clean_n=int(base[n-1,i]==target),
                       correct_n=int(pred[n-r,k,i]==target) if r<n else "",
                       correct_n10=int(pred[n+10-r,k,i]==target) if r<n else "")


def interventions(model, device, spec, path, n, count):
    """Replay all r<T; sample masks without consulting correctness. Shared dev questions."""
    q = questions(n, count, 5190)
    weights = budget_weights(spec,n)
    limit = max(n,max(weights))
    end = limit+10
    copies = len(list(masks(torch.zeros(count,dtype=torch.long),n,1)))
    scores, _, states = trajectory(model, q, device, end, store=True, copies=copies)
    base = scores.argmax(-1).cpu().numpy()
    for kind in ("init", "op"):
        other, d = donor(q, kind)
        alt_logits, _, alt_states = trajectory(model, other, device, end, store=True, copies=copies)
        alt = alt_logits.argmax(-1).cpu().numpy()
        raw = dict(x=q.tokens.numpy(), trace=q.trace.numpy(), donor=other.tokens.numpy(),
                   donor_trace=other.trace.numpy(), edit=d.numpy(), base=base, alt=alt)
        for r in range(1, limit):
            h, b = states[r-1], alt_states[r-1]
            pos = torch.arange(n+1, device=device)
            if not torch.equal(h[pos < d.to(device)[:,None]], b[pos < d.to(device)[:,None]]):
                raise ValueError("Causal mismatch before edit")
            mask_list = list(masks(d,n,r))
            raw["modes"] = np.array([mode for mode,_ in mask_list])
            mask = torch.stack([mask for _,mask in mask_list])
            direction = F.normalize(torch.randn(h.shape, generator=generator(2190000+100*n+r)),dim=-1)
            direction = direction.to(device)
            joint = torch.stack([patch(h,b,m.to(device),mode,direction) for mode,m in mask_list])
            delta = (joint-h).norm(dim=-1)
            raw[f"mask_{r}"] = mask.numpy()
            raw[f"delta_{r}"] = delta.cpu().numpy()
            raw[f"relative_{r}"] = (delta/h.norm(dim=-1).clamp_min(1e-8)).cpu().numpy()
            # Re-read after the swap (legacy saved states were pre-swap).
            joint = joint.flatten(0,1)
            reads = []
            for t in range(r,end+1):
                if t>r:
                    joint = model.advance(joint)
                reads.append(model.readout(joint[:, -1]))
            stack = torch.stack(reads)
            if not torch.isfinite(stack).all():
                raise FloatingPointError("Nonfinite intervention logits")
            seq = stack.argmax(-1).view(len(reads),len(mask_list),count).cpu().numpy()
            raw[f"pred_{r}"] = seq
            # Only the suffix of the trajectory starting at r was replaced.
            for m, (mode, selected) in enumerate(mask_list):
                p = np.concatenate((base[:r-1], seq[:,m]), axis=0)
                expected_control = {"self":base, "whole_control":alt}.get(mode)
                mismatch = 0 if expected_control is None else int((seq[:,m]!=expected_control[r-1:]).sum())
                available = selected.any(1).numpy()
                nonzero = (raw[f"delta_{r}"][m]>0).any(1)
                prefix = dict(n=n, donor=kind, r=r, mode=mode, total=count,
                              eligible=int(available.sum()), selected=int(selected.sum()),
                              nonzero_examples=int(nonzero.sum()), eq_selected=int(selected[:,-1].sum()),
                              immediate_flip=int(((p[r-1]!=base[r-1]) & available).sum()),
                              replay_mismatch=mismatch)
                for row in compare_paths(p,base,alt,q.answers.numpy(),other.answers.numpy(),
                                         r,available,weights,n):
                    yield {**prefix, **row}
        np.savez_compressed(path/f"paired-{n}-{kind}.npz", **raw)
        table(path/f"sites-{n}-{kind}.csv",
              (row for r in range(1, limit) for row in strata(raw,r,n,kind)))


@torch.no_grad()
def evaluate(model, device, spec, path, *, clean_n, detail_n, clean_size, pairs, fit, test):
    model.eval()
    curves, budgets = [], []
    for n in clean_n:
        rows, expected_rows = clean(model,device,spec,path,n,clean_size)
        curves.extend(rows)
        budgets.extend(expected_rows)
    table(path/"clean.csv", curves)
    table(path/"budgets.csv", budgets)
    table(path/"probes.csv", (row for n in detail_n for row in probes(model,device,n,path,fit,test)))
    table(path/"paired.csv", (row for n in detail_n
                              for row in interventions(model,device,spec,path,n,pairs)))
    with (path/"paired.csv").open(encoding="utf-8") as f:
        if any(int(row["replay_mismatch"]) for row in csv.DictReader(f)):
            raise ValueError("Replay changed a prediction: check batched numerics and controls")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=CASES, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    device = torch.device(args.device)
    model, step = restore(args.checkpoint,args.case,device)
    spec = recipe(args.case)
    ns = list(range(2, spec["cap"]+1))
    options = dict(clean_n=ns, detail_n=[n for n in (6,12,20,24) if n<=spec["cap"]],
                   clean_size=256, pairs=32, fit=512, test=256)
    args.out.mkdir(parents=True,exist_ok=False)
    write_json(args.out/"manifest.json",dict(spec=spec, step=step, options=options, split="validation",
               checkpoint=digest(args.checkpoint), frozen=digest(__file__),
               diagnostics=digest(Path(__file__).with_name("diagnostics.py"))))
    evaluate(model,device,spec,args.out,**options)
    write_json(args.out/"done.json",{f.name:digest(f) for f in args.out.iterdir() if f.is_file()})


if __name__ == "__main__":
    main()
