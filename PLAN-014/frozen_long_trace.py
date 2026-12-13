"""Read-only, batch-aligned E10 replay. No training or checkpoint writing."""
from collections import defaultdict
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F

from stage1_data import collate
from stage1_eval import array, with_fields
from stage1_model import _gather_nodes

CUTS = (0, 1, 2, 5, 10, 20, 50, 100, 200, 300, 500)
WINDOWS = ((1, 5), (6, 20), (21, 50), (51, 100), (101, 200), (201, 500))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def decisions(out):
    return torch.stack((out.distance_logits.argmax(-1), out.reach_logit >= 0,
                        out.pred_logits.argmax(-1)), -1).to(torch.uint8)


def finite(out):
    return torch.stack([torch.isfinite(a).all() for a in
                        (*out.state, out.distance_logits, out.reach_logit, out.pred_logits)]).all()


@contextmanager
def observe(model):
    """Tap intermediate values, never replace a forward result or change model code."""
    state = {}
    handles = []

    def save(layer, args, result):
        state[layer] = result

    for block in model.layers:
        handles.append(block.qkv.register_forward_hook(save))
    if model.config.arm == "C":
        handles.append(model.hidden_gate.register_forward_hook(save))
    try:
        yield state
    finally:
        for handle in handles:
            handle.remove()


def signals(model, taps, layout, out, prev, parents):
    p = out.distance_logits.softmax(-1)
    top = p.topk(2).values
    d, r, h = out.state
    measures = dict(margin=top[..., 0]-top[..., 1], entropy=-torch.special.xlogy(p, p).sum(-1),
                    code_change=(d-prev[0]).norm(dim=-1), reach_change=(r-prev[1]).abs())
    if model.config.arm == "C":
        ln = model.hidden_in[0]
        g = taps[model.hidden_gate].sigmoid()
        measures.update(gate=g.mean(-1), gate_low=(g < .1).float().mean(-1),
                        gate_high=(g > .9).float().mean(-1), h_norm=h.norm(dim=-1),
                        h_step=(h-prev[2]).norm(dim=-1),
                        h_cos=F.cosine_similarity(h, prev[2], dim=-1),
                        ln_step=(ln(h)-ln(prev[2])).norm(dim=-1))
    indices, types, mask, _ = layout
    b, n, k = indices.shape
    edge = torch.cat((model.self_edge_emb, model.edge_emb.weight))
    for i, layer in enumerate(model.layers, 1):
        q, key, _ = taps[layer.qkv].chunk(3, dim=-1)
        keys = _gather_nodes(key, indices).reshape(b, n, k, layer.heads, layer.head_dim)
        scores = (q.reshape(b, n, 1, layer.heads, layer.head_dim) * keys).sum(-1) * layer.head_dim**-.5
        scores = scores + F.embedding(types, layer.edge_score(edge))
        weights = scores.masked_fill(~mask.unsqueeze(-1), torch.finfo(scores.dtype).min).softmax(2)
        best = (weights[:, :, 1:] * parents.unsqueeze(-1)).sum(2)
        for j in range(layer.heads):
            measures[f"self_L{i}_{j}"] = weights[:, :, 0, j]
            measures[f"best_L{i}_{j}"] = best[:, :, j]
    residual = (weights[:, :, 0].mean(-1)-out.self_attention).masked_fill(~mask[:, :, 0], 0.)
    return measures, residual.abs().max()


def truth_states(batch, model):
    return [with_fields((batch.distance[0], batch.distance[0], None), batch.target(i), model)[:2]
            for i in range(len(batch.distance))]


@torch.inference_mode()
def trace(model, examples, device, extra, mode, *, diagnostics=True):
    """Keep uint8 decisions, scalar group sums and a short exact state tail per batch."""
    batch = collate(examples).to(device)
    x = batch.inputs
    layout = model._layout(x)
    depth = max(e.depth for e in examples)
    valid = x.valid & ~x.source
    state = model.initial_state(x)
    truth = truth_states(batch, model)
    prior_ok = valid
    replay = mode == "TF" and model.config.arm != "C"
    records, checks, summaries, comparisons = [], [], [], []
    tail = []
    last = depth + extra
    with observe(model) as taps:
        for t in range(1, last+1):
            # With h absent, TF from a stationary target is deterministic. Recheck
            # at several actual late iterations before reusing the stationary output.
            reuse = replay and t > depth+1 and t-depth not in (*CUTS, extra)
            if reuse:
                records.append(records[depth])
                continue
            before = state
            if mode == "TF":
                state = (*truth[min(t-1, depth)], state[2])
            out = model._step(x, state, layout)
            state = out.state
            dec = decisions(out)
            checks.append(finite(out))
            if replay and t > depth+1:
                checks.append((dec == records[depth]).all())
            records.append(dec)
            if not diagnostics:
                continue
            d, r, parents = batch.target(t)
            pd, pr, _ = batch.target(t-1)
            ok = (r == dec[..., 1].bool()) & (~r | (dec[..., 0] == d))
            if not replay or t <= depth+1:
                values, mismatch = signals(model, taps, layout, out, before, parents)
                matrix = torch.stack(list(values.values()), -1)
                checks.extend((mismatch <= 1e-6, torch.isfinite(matrix).all()))
                masks = dict(all=valid, correct=valid & ok, wrong=valid & ~ok,
                             new=valid & r & ~pr, revised=valid & pr & r & (d < pd),
                             unchanged=valid & pr & r & (pd == d),
                             broken=valid & prior_ok & ~ok, fixed=valid & ~prior_ok & ok)
                # Aggregate over nodes only. Keep graph dimension to align by H later.
                grouped = torch.stack(list(masks.values()), -1).transpose(1, 2).double()
                summaries.append(torch.cat((grouped.sum(-1, keepdim=True), grouped @ matrix.double()), -1))
                prior_ok = ok
            if not replay and t > depth + extra - 45:
                if len(tail) == 8:
                    # Include source h. Padding is always zero. Compare recurrent state,
                    # not just the argmax or a summary/hash of a floating point vector.
                    if mode == "TF":
                        parts = (state[2],)
                    else:
                        parts = state
                    same = []
                    for old in reversed(tail):
                        prior = (old[2],) if mode == "TF" else old
                        same.append(torch.stack([(a == b).flatten(1).all(1)
                                                 for a, b in zip(parts, prior)]).all(0))
                    comparisons.append(torch.stack(same, -1))
                    tail.pop(0)
                tail.append(state)
    check(bool(torch.stack(checks).all()), f"{mode} nonfinite, inconsistent attention or nonstationary TF")
    raw = array(torch.stack(records))
    if not diagnostics:
        return raw
    grouped = array(torch.stack(summaries))
    labels = ["n", *values.keys()]
    names = list(masks)
    result = defaultdict(lambda: np.zeros((len(names), len(labels))))
    periodic = []
    for i, ex in enumerate(examples):
        h = ex.depth
        for j in range(h):
            result["round", j+1] += grouped[j, i]
        stop = min(extra, 1) if replay else extra
        for j in range(stop+1):
            result["extra", j] += grouped[h-1+j, i]
        if comparisons:
            end = len(comparisons) - (depth-h)
            if end >= 32:
                same = array(torch.stack(comparisons[end-32:end])[:, i].all(0))
                periodic.append((ex.seed, int(same.argmax()+1) if same.any() else 0))
    return raw, result, labels, names, periodic


def count_replay(ex, fr, tf, totals, extra=50):
    """Independent reconstruction of historical integer counters from saved decisions."""
    h, n = ex.depth, len(ex.neighbors)
    end = h+extra
    nodes = np.arange(n) != ex.source
    steps = np.minimum(np.arange(1, end+1), h)
    d = ex.distance[steps]
    r = d >= 0
    bits = ex.parent_bits[steps]
    prev = ex.distance[np.minimum(np.arange(end), h)]
    masks = dict(all=np.broadcast_to(nodes, r.shape), newly_reached=nodes & r & (prev < 0),
                 revised=nodes & r & (prev > d), settled=nodes & r & (prev == d))
    masks["held_final"] = masks["settled"] & (d == ex.distance[h])
    fields = {}
    for key, seq in (("fr", fr), ("tf", tf)):
        g, reached, slot = seq[:end, :n].transpose(2, 0, 1)
        legal = (bits & (1 << slot)) != 0
        unique = r & ((bits & (bits-1)) == 0)
        joint = (r == reached) & (~r | (d == g))
        if key == "fr":
            available = masks["settled"] & np.vstack((np.zeros(n, bool), joint[:-1]))
            fields.update(valid_nodes=np.ones_like(r), distance_nodes=r, true_unreached=~r,
                          unique_nodes=unique, fr_miscorrection_opportunities=available,
                          fr_miscorrections=available & ~joint)
        for name, cond in dict(hits=r & (g == d), joint_hits=joint, pred_hits=r & legal,
                               unique_pred_hits=unique & legal, false_reach=~r & (reached != 0),
                               false_unreach=r & (reached == 0)).items():
            fields[key+"_"+name] = cond
    for bucket, mask in masks.items():
        stop = end if bucket == "all" else h
        counts = np.stack([(mask[:stop] & cond[:stop]).sum(1) for cond in fields.values()], -1)
        for j in range(stop):
            key = ("round", str(j+1), bucket) if j < h else ("extra", str(j+1-h), bucket)
            totals[key].update(dict(zip(fields, counts[j].tolist())))
        totals["overall", "all", bucket].update(dict(zip(fields, counts[:h].sum(0).tolist())))
        if bucket == "all":
            totals["terminal", "H", bucket].update(dict(zip(fields, counts[h-1].tolist())))
