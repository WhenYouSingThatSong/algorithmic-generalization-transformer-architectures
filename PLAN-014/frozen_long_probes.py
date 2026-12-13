"""Matched interventions on copies of the original frozen states. No branch writes back."""
from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np
import torch

from frozen_long_metrics import read_graph
from frozen_long_trace import ANCHORS, CUTS, check, decisions, finite, trace, truth_states
from stage1_data import collate
from stage1_eval import array
from stage1_frozen_hidden import intervene


def sites(ex):
    """Use only truth. Do not require that either model get the site right."""
    candidates = []
    for t in range(1, ex.depth):
        was, now, nxt = ex.distance[t-1:t+2]
        revised = (was >= 0) & (now < was)
        for v in np.flatnonzero((now >= 0) & (nxt < now) & (np.arange(len(now)) != ex.source)):
            nbr = ex.neighbors[v]
            legal = (ex.parent_bits[t+1, v] & (1 << np.arange(len(nbr)))) != 0
            if legal.sum() != 1:
                continue
            u = int(nbr[legal][0])
            if not revised[u]:
                continue
            other = [int(x) for x in nbr[~legal] if x >= 0 and revised[x]]
            diff = was[u]-now[u]
            w = min(other, key=lambda x: (abs((was[x]-now[x])-diff), x), default=-1)
            candidates.append((t, int(v), u, w))
    # Keep a matched pair if possible. Score unmatched sites separately.
    return next((p for p in candidates if p[3] >= 0), candidates[0] if candidates else None)


def steady_site(ex):
    d = ex.distance[-1]
    for v in range(len(d)):
        if v == ex.source or not ex.base+1 < d[v] < 143:
            continue
        donors = []
        for delta in (-1, 1):
            a = np.flatnonzero((d == d[v]+delta) & (np.arange(len(d)) != ex.source))
            donors.append(int(a[0]) if len(a) else -1)
        if min(donors) >= 0:
            return (v, *donors)
    return None


def select(states, steps):
    return tuple(torch.stack([states[t][j][i] for i, t in enumerate(steps)]) for j in range(3))


def step_sequence(model, x, layout, state, length):
    raw, checks = [], []
    for _ in range(length):
        out = model._step(x, state, layout)
        checks.append(finite(out))
        raw.append(decisions(out))
        state = out.state
    check(bool(torch.stack(checks).all()), "nonfinite probe state")
    return array(torch.stack(raw))


def affected(ex, node, target):
    nbr = ex.neighbors
    upstream = np.flatnonzero(np.isin(np.arange(len(nbr)), nbr[node]))
    child = np.flatnonzero((nbr == node).any(1))
    two = int(np.isin(nbr[target], child).sum())
    return upstream, child, two


def tally(ex, original, variant, start, sums, tag, site, stable, changed):
    """Compare exactly the same nodes against their unperturbed trajectory."""
    n = len(ex.neighbors)
    target, node = site
    ix = np.arange(n) != ex.source
    if node >= 0:
        up, down, _ = affected(ex, node, target)
        masks = dict(target=np.arange(n) == target, edited=np.arange(n) == node,
                     incoming=np.isin(np.arange(n), up), downstream=np.isin(np.arange(n), down),
                     other=np.arange(n) != node)
    else:
        masks = dict(stable=stable, recovered_before=original[0] & ~stable,
                     wrong_at_start=~original[0])
    masks["all"] = ix
    truth = ex.distance[np.minimum(start+np.arange(1, len(variant)+1), ex.depth)]
    dist = variant[:, :n, 0]
    reach = variant[:, :n, 1].astype(bool)
    joint = (reach == (truth >= 0)) & (~reach | (truth == dist))
    clean = original[1:]
    for label, mask in masks.items():
        take = mask & ix
        for window in (1, 5, 20, "all20"):
            sel = slice(None) if window == "all20" else slice(window-1, window)
            a, b = clean[sel, take], joint[sel, take]
            c = sums[(*tag, label, window)]
            c.update(graphs=int(take.any()), changes=int(changed and take.any()),
                     n=a.size, clean=int(a.sum()), hits=int(b.sum()),
                     rescued=int((~a & b).sum()), harmed=int((a & ~b).sum()))


def one_site(model, batch, state, old, specs, mode, delta):
    edited = tuple(z.clone() for z in state)
    records = []
    for i, spec in enumerate(specs):
        if spec is None:
            continue
        if mode.startswith("rollback"):
            _, v, u, match = spec
            node = u if mode == "rollback_best" else match
            if node < 0:
                continue
            donor = node
            for dest, src in zip(edited, old):
                dest[i, node] = src[i, node]
        else:
            v, low, high = spec
            node = v
            donor = low if delta < 0 else high
            label = int(batch.distance[-1, i, v]) + delta
            if mode == "fields":
                edited[0][i, v] = model.distance_codebook[label]
                edited[1][i, v] = 1.
                donor = -1
            elif mode == "fields_h":
                edited[0][i, v] = model.distance_codebook[label]
                edited[1][i, v] = 1.
                edited[2][i, v] = state[2][i, donor]
            else:
                for dest, src in zip(edited, state):
                    dest[i, v] = src[i, donor]
        diff = [float((a[i, node]-b[i, node]).norm()) for a, b in zip(edited, state)]
        records.append((i, v, node, donor, diff))
    return edited, records


@torch.inference_mode()
def short_probes(model, examples, device, clean_db, split, folder, *, count=100):
    """First 100 by graph seed. Keep the original 32-graph tensor layout during branching."""
    sums, raw, log, eligibility = defaultdict(Counter), {}, [], []
    for lo in range(0, count, 32):
        group = examples[lo:lo+32]
        take = min(count-lo, len(group))
        batch = collate(group).to(device)
        x = batch.inputs
        layout = model._layout(x)
        truth = truth_states(batch, model)
        hh = [e.depth for e in group]
        active, steady = [sites(e) for e in group], [steady_site(e) for e in group]
        for i, e in enumerate(group[:take]):
            eligibility.append(dict(graph=e.seed, eligible=int(active[i] is not None),
                                    matched=int(active[i] is not None and active[i][3] >= 0),
                                    bilateral=int(steady[i] is not None)))
        steps = [p[0] if p else 1 for p in active]
        needed = set(steps) | {t-1 for t in steps} | {h+k for h in hh for k in ANCHORS}
        fr = tf = model.initial_state(x)
        saved, forced = {0:fr}, {}
        checks = []
        for t in range(1, max(needed)+1):
            a = model._step(x, fr, layout)
            b = model._step(x, (*truth[min(t-1, len(truth)-1)], tf[2]), layout)
            checks.extend((finite(a), finite(b)))
            fr, tf = a.state, b.state
            if t in needed:
                saved[t], forced[t] = fr, b.state
        check(bool(torch.stack(checks).all()), "nonfinite anchor")
        baseline = [read_graph(e, clean_db[str(e.seed)])[3] for e in group[:take]]
        for anchor in ("moving", *ANCHORS):
            ts = steps if anchor == "moving" else [h+anchor for h in hh]
            start = select(saved, ts)
            clone = tuple(a.clone() for a in start)
            original = step_sequence(model, x, layout, clone, 20)
            for i, e in enumerate(group[:take]):
                expected = clean_db[str(e.seed)][ts[i]:ts[i]+20]
                check(np.array_equal(original[:, i, :len(e.neighbors)], expected),
                      f"branch identity at {e.seed}/{anchor}")
            if anchor != "moving":
                h_tf = select(forced, ts)[2]
                d, r, h = start
                td, tr = truth[-1]
                top = torch.as_tensor(np.stack([np.pad(clean_db[str(e.seed)][t-1, :, 0],
                       (0, d.shape[1]-len(e.neighbors))) for e,t in zip(group,ts)]), device=device)
                hard = model.distance_codebook[top.long()]
                hard = torch.where(x.source[..., None], td, hard).masked_fill(~x.valid[..., None], 0.)
                shuffled = intervene([start], [batch], [len(e.neighbors) for e in group],
                                     "within_graph", anchor+1)[0]
                variants = dict(identity=clone, fr_tf=(d,r,h_tf), truth_fr=(td,tr,h),
                                truth_tf=(td,tr,h_tf), hard_distance=(hard,r,h),
                                zero=(d,r,torch.zeros_like(h)), shuffle=shuffled)
                for mode, state in variants.items():
                    branch = original if mode == "identity" else step_sequence(model,x,layout,state,20)
                    for i, e in enumerate(group[:take]):
                        t, n = ts[i], len(e.neighbors)
                        stable = baseline[i][e.depth-1:t].all(0)
                        diffs = [float((a[i,:n]-b[i,:n]).norm()) for a,b in zip(state,start)]
                        raw[f"{e.seed}_{anchor}_{mode}"] = branch[:, i, :n]
                        log.append(dict(graph=e.seed, anchor=anchor, t=t, mode=mode, delta=0,
                                        code_norm=diffs[0], reach_norm=diffs[1], h_norm=diffs[2]))
                        tally(e, baseline[i][t-1:t+20], branch[:,i], t, sums, (anchor,mode,0),
                              (-1,-1), stable, any(diffs))
            if anchor == "moving":
                modes = (("rollback_best", 0), ("rollback_other", 0))
                old = select(saved, [t-1 for t in steps])
            else:
                modes = [(mode, delta) for mode in ("fields", "fields_h", "soft") for delta in (-1, 1)
                         if anchor or split == "sparse"]
                old = None
            for mode, delta in modes:
                changed, records = one_site(model,batch,start,old,active if anchor=="moving" else steady,mode,delta)
                if not records:
                    continue
                result = step_sequence(model,x,layout,changed,20)
                for i, v, node, donor, diff in records:
                    if i >= take:
                        continue
                    e, t = group[i], ts[i]
                    n = len(e.neighbors)
                    raw[f"{e.seed}_{anchor}_{mode}_{delta}"] = result[:,i,:n]
                    _, down, two = affected(e,node,v)
                    target_edges = e.neighbors[v]
                    other = target_edges[(target_edges >= 0) & (target_edges != node)]
                    before = clean_db[str(e.seed)][t-1,node]
                    if mode.startswith("rollback"):
                        after = clean_db[str(e.seed)][t-2,node]
                    elif mode == "soft":
                        after = clean_db[str(e.seed)][t-1,donor]
                    else:
                        after = (int(e.distance[-1,node])+delta, 1)
                    log.append(dict(graph=e.seed, anchor=anchor, t=t, mode=mode, delta=delta,
                                    target=v, node=node, donor=donor, before=int(before[0]),
                                    before_r=int(before[1]), after=int(after[0]), after_r=int(after[1]),
                                    actual_change=int(tuple(before[:2]) != tuple(after[:2])),
                                    target_before=int(baseline[i][t-1,v]), child_count=len(down),
                                    other_affected_inputs=int(np.isin(other,down).sum()),
                                    wrong_other_inputs=int((~baseline[i][t-1,other]).sum()),
                                    two_paths=two, code_norm=diff[0], reach_norm=diff[1], h_norm=diff[2]))
                    tally(e,baseline[i][t-1:t+20],result[:,i],t,sums,(anchor,mode,delta),
                          (v,node),None,any(diff))
                    if anchor=="moving" and active[i][3] >= 0:
                        tally(e,baseline[i][t-1:t+20],result[:,i],t,sums,(anchor,mode+"_matched",delta),
                              (v,node),None,any(diff))
            check(all(torch.equal(a,b) for a,b in zip(start,clone)), "modified branch origin")
    np.savez_compressed(folder/"interventions.npz", **raw)
    return dict(branches=[dict(anchor=a,mode=m,delta=d,zone=z,window=w,**counts)
                          for (a,m,d,z,w),counts in sums.items()], sites=log, eligibility=eligibility)


@torch.inference_mode()
def zero_base(model, examples, device, clean_db, folder):
    rows, states = [], {}
    for lo in range(0, len(examples), 32):
        group = [replace(e, base=0, distance=np.where(e.distance >= 0, e.distance-e.base, -1))
                 for e in examples[lo:lo+32]]
        raw = trace(model, group, device, 50, "FR", diagnostics=False)
        for i,e in enumerate(group):
            ref = examples[lo+i]
            a = clean_db[str(e.seed)][:e.depth+50]
            b = raw[:e.depth+50,i,:len(e.neighbors)]
            states[str(e.seed)] = b
            j = np.arange(len(e.neighbors)) != e.source
            x = read_graph(ref, a)[3][:,j]
            y = read_graph(e, b)[3][:,j]
            for k in CUTS:
                if k > 50:
                    continue
                t = e.depth-1+k
                residual = a[t,j,0].astype(int)-b[t,j,0]-ref.base
                rows.append(dict(graph=e.seed, b=ref.base, offset=k, n=int(j.sum()),
                                 original=int(x[t].sum()), shifted=int(y[t].sum()),
                                 rescued=int((y[t]&~x[t]).sum()), harmed=int((x[t]&~y[t]).sum()),
                                 abs_shift_sum=int(abs(residual).sum())))
    np.savez_compressed(folder/"b0.npz", **states)
    return rows


@torch.inference_mode()
def sparse_hidden(model, examples, device):
    batches = [collate(examples[i:i+32]).to(device) for i in range(0, len(examples), 32)]
    sizes = [len(e.neighbors) for e in examples]
    rows = []
    for mode in ("clean", "zero", "mean", "cross_graph"):
        current = [model.initial_state(b.inputs) for b in batches]
        sums = Counter()
        for t in range(1, max(e.depth for e in examples)+1):
            for i,b in enumerate(batches):
                out = model.step(b.inputs,current[i])
                check(bool(finite(out)), f"sparse hidden {mode}")
                current[i] = out.state
                d, r, p = b.target(t)
                mask = b.inputs.valid & ~b.inputs.source & (b.depth[:,None] >= t) & r
                g, reach, slot = decisions(out).unbind(-1)
                sums.update(n=int(mask.sum()), hits=int((mask & (g == d)).sum()),
                            joint=int((mask & (g == d) & reach.bool()).sum()),
                            pred=int((mask & p.gather(-1,slot.long().unsqueeze(-1)).squeeze(-1)).sum()))
            if mode != "clean":
                current = intervene(current, batches, sizes, mode, t)
        rows.append(dict(mode=mode, **sums))
    return rows


@torch.inference_mode()
def numerical(model, examples, device, clean_db, extra):
    """Repeat the first two graphs, once at historical batch size and once alone."""
    rows = []
    for group in (examples[:32], examples[:2]):
        x = collate(group).to(device).inputs
        expected = [clean_db[str(e.seed)] for e in group[:2]]
        first = [None, None]
        flags = []
        for t,out in enumerate(model.rollout(x, max(e.depth for e in group)+extra), 1):
            flags.append(finite(out))
            raw = array(decisions(out)[:2])
            for i,ex in enumerate(group[:2]):
                if t > len(expected[i]) or first[i]:
                    continue
                diff = raw[i,:len(ex.neighbors)] != expected[i][t-1]
                if diff.any():
                    v, field = np.argwhere(diff)[0]
                    a,b = out.distance_logits[i,v].softmax(-1).topk(2).values
                    first[i] = dict(t=t, node=int(v), field=("d","r","pred")[field],
                                    reference=int(expected[i][t-1,v,field]), actual=int(raw[i,v,field]),
                                    margin=float(a-b), reach_margin=float(out.reach_logit[i,v].abs()))
        check(bool(torch.stack(flags).all()), "nonfinite numerical check")
        for i,ex in enumerate(group[:2]):
            rows.append(dict(graph=ex.seed, batch_size=len(group), matches=int(not first[i]),
                             **(first[i] or {})))
        if len(group) == 32:
            check(not any(first), f"same-layout repeat changed {first}")
    return rows
