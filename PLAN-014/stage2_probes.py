"""Paired frozen soft-state tests, plus one-hop reference on the same oracle sites."""
from dataclasses import dataclass, replace
from random import Random

import numpy as np
import torch

from stage1_codebook_eval import write_csv
from stage1_data import collate
from stage1_model import distance_decision
from stage2_sites import exact_effect, sample


@dataclass
class Probe:
    t: int
    target: int
    donor: int
    # Oracle-only counterfactual. Never fed as a replacement to the network.
    changes: dict
    edge: tuple = ()


def graph_edit(ex, rng):
    """Change one edge on an optimal prefix. Retain only value-changing edits."""
    edges = [(int(v),j) for v,bits in enumerate(ex.parent_bits[-1])
             for j in range(ex.weights.shape[1]) if int(bits) & (1 << j)]
    rng.shuffle(edges)
    for v,j in edges:
        weights = ex.weights.copy()
        w = int(weights[v,j])
        weights[v,j] = w-1 if w > 1 else 2
        d = ex.distance[0].astype(np.int64)
        options = []
        for t in range(1,ex.depth+1):
            prev = d[ex.neighbors]
            d = np.where((ex.neighbors >= 0) & (prev >= 0), prev+weights, 10**8).min(1)
            d[d == 10**8] = -1
            d[ex.source] = ex.base
            if d[v] != ex.distance[t,v]:
                changed = {int(i):int(d[i]) for i in np.flatnonzero(d != ex.distance[t])}
                options.append(Probe(t,v,v,changed,(v,j,int(weights[v,j]))))
        if options:
            return rng.choice(options)
    return None


def choose(ex, mode):
    rng = Random(f"s2-d01-eval/{ex.seed}/{mode}")
    if mode == "edited_graph":
        return graph_edit(ex,rng)
    if mode == "rollback":
        # One round stale on a strict finite revision; may have no eligible site.
        new, old = ex.distance[1:], ex.distance[:-1]
        pairs = np.argwhere((new>=0) & (old>new))
        if not len(pairs):
            return None
        k,v = map(int,rng.choice(pairs))
        return Probe(k+1,v,v,{v:int(old[k,v])})
    site = sample(ex.distance,ex.source,ex.depth+1,rng,phase=mode)
    if site:
        return Probe(site.t,site.target,site.donor,{site.target:site.truth+site.delta})


def snapshot(trace, probes, lag=0):
    return tuple(torch.stack([trace[p.t-1-lag].state[j][i] for i,p in enumerate(probes)])
                 for j in range(3))


def branch(model, batch, trace, probes, mode):
    original = snapshot(trace,probes)
    if mode == "edited_graph":
        weights = batch.inputs.weights.clone()
        for i,p in enumerate(probes):
            v,j,w = p.edge
            weights[i,v,j] = w
        other = model(replace(batch.inputs,weights=weights),max(p.t for p in probes))
        donor = snapshot(other,probes)
        decisions = [distance_decision(other[p.t-1])[i] for i,p in enumerate(probes)]
    else:
        lag = int(mode == "rollback")
        donor = snapshot(trace,probes,lag) if lag else original
        decisions = [distance_decision(trace[p.t-1-lag])[i] for i,p in enumerate(probes)]
    rows,v,u = zip(*[(i,v,v if p.edge else p.donor) for i,p in enumerate(probes) for v in p.changes])
    index = torch.tensor([rows,v,u],device=original[0].device)
    rows,v,u = index
    changed = tuple(x.clone() for x in original)
    for dest,src in zip(changed,donor):
        dest[rows,v] = src[rows,u]
    after = torch.stack(decisions)[rows,u]
    return changed,after.cpu().tolist()


def decisions(trace):
    return torch.stack([torch.where(out.reach_logit>=0,distance_decision(out),-1)
                        for out in trace]).cpu().numpy()


@torch.inference_mode()
def probe_batch(model, examples, probes, mode, device, window=30):
    batch = collate(examples).to(device)
    x = batch.inputs
    trace = model(x,max(p.t for p in probes)+window)
    clean = decisions(trace)
    state,after = branch(model,batch,trace,probes,mode)
    init_reach = (state[1]>=.5).cpu().numpy()
    layout = model._layout(x)
    outputs = []
    for _ in range(window):
        out = model._step(x,state,layout)
        outputs.append(out)
        state = out.state
    damaged = decisions(outputs)
    cursor = 0
    for i,(ex,p) in enumerate(zip(examples,probes,strict=True)):
        truth = ex.distance[np.minimum(ex.depth,np.arange(p.t,p.t+window+1))]
        normal = clean[p.t-1:p.t+window,i,:len(ex.neighbors)]
        altered = damaged[:,i,:len(ex.neighbors)]
        outside = np.ones(len(ex.neighbors),bool)
        outside[[ex.source,*p.changes]] = False
        next_errors = (normal[1:]==truth[1:]) & (altered!=truth[1:]) & outside
        changed = {}
        for v in p.changes:
            changed[v] = int(after[cursor]) if init_reach[i,v] else -1
            cursor += 1
        oracle = list(exact_effect(ex,p,p.t+window,overrides=p.changes))
        v = p.target
        ok = altered[:,v] == truth[1:,v]
        yield dict(graph=ex.seed,mode=mode,t=p.t,H=ex.depth,node=v,donor=p.donor,
                   edge=" ".join(map(str,p.edge)),block=len(changed),
                   oracle_changes=" ".join(f"{k}:{d}" for k,d in p.changes.items()),
                   assigned=" ".join(f"{k}:{d}" for k,d in changed.items()),
                   delta=p.changes[v]-int(truth[0,v]),truth=int(truth[0,v]),
                   before=int(normal[0,v]),after=changed[v],initial_ok=int(normal[0,v]==truth[0,v]),
                   changed=int(normal[0,v]!=changed[v]),next_ok=int(ok[0]),end_ok=int(ok[-1]),
                   clean_next_ok=int(normal[1,v]==truth[1,v]),clean_end_ok=int(normal[-1,v]==truth[-1,v]),
                   first_ok=int(ok.argmax()+1) if ok.any() else None,
                   new_outside=int(next_errors.sum()),oracle_outside=sum(e["outside"] for e in oracle),
                   new_by_round=" ".join(map(str,next_errors.sum(1))),
                   oracle_by_round=" ".join(str(e["outside"]) for e in oracle),
                   clean=" ".join(map(str,normal[:,v])),damaged=" ".join(map(str,altered[:,v])),
                   targets=" ".join(map(str,truth[:,v])))


def soft_probes(model,data,device,out):
    model.eval()
    rows = []
    for split in ("test_id","depth20","sparse"):
        for mode in ("active","stable","rollback","edited_graph"):
            selected = [(ex,p) for ex in data[split] if (p:=choose(ex,mode)) is not None]
            for k in range(0,len(selected),32):
                examples,probes = zip(*selected[k:k+32])
                rows.extend(dict(split=split,attempted=len(data[split]),**r)
                            for r in probe_batch(model,examples,probes,mode,device))
    write_csv(out/"soft-probes.csv",rows,[])
    return rows
