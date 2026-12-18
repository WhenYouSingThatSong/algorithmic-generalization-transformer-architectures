"""Small, independent edge-list oracle, head loss and gradient checks."""
import numpy as np
import torch
from torch.nn import functional as F
from supervision import Policy, D1, masked_loss
from stage1_model import round_loss
from stage2_transfer import START

def slow_reference(b, intervention, d3):
    masks = intervention.skip.numpy()
    expected = np.zeros_like(masks)
    hold = np.zeros_like(expected)
    for t, sites in intervention.groups.items():
        for i, graph, s in sites:
            n = int(b.inputs.valid[i].sum())
            src = int(b.inputs.source[i].long().argmax())
            edges = [[(k, u, w) for k, (u, w) in enumerate(zip(ns, ws)) if w]
                     for ns, ws in zip(b.inputs.neighbors[i].tolist(), b.inputs.weights[i].tolist())]
            d, a, _ = b.target(t)
            state = [int(v) if ok else None for v, ok in zip(d[i].tolist(), a[i].tolist())]
            state[s.target] = state[s.donor]
            for r in range(t+1, len(masks)):
                d, a, p = b.target(r)
                nxt = [None]*n
                nxt[src] = int(d[i,src])
                prev, was_reached, _ = b.target(r-1)
                for v in range(n):
                    if v == src:
                        continue
                    choices = {k:state[u]+w for k,u,w in edges[v] if state[u] is not None}
                    nxt[v] = min(choices.values(), default=None)
                    opts = {k for k,c in choices.items() if c == nxt[v]}
                    expected[r,0,i,v] = (nxt[v] is not None) != bool(a[i,v])
                    if a[i,v]:
                        expected[r,1,i,v] = nxt[v] != int(d[i,v])
                        if (v != s.target and was_reached[i,v] and prev[i,v] == d[i,v]
                                and nxt[v] != int(d[i,v])):
                            hold[r,:,i,v] = True
                        expected[r,2,i,v] = opts != set(p[i,v].nonzero().flatten().tolist())
                state = nxt
            assert d3.hold_counts[graph] == hold[t+1:,1,i].sum(1).tolist()
    np.testing.assert_array_equal(expected, masks)
    np.testing.assert_array_equal(hold, d3.skip.numpy())

def cases(b, seeds):
    counts = np.zeros(3, dtype=int)
    phases = set()
    deltas = set()
    ties = 0
    for seed in seeds:
        policy = Policy(seed, "D2")
        assert policy.prepare(b, START-1, 2) is None
        for slot in range(5):
            step, slack = START+slot, 2+slot
            tr = policy.prepare(b, step, slack)
            assert tr.groups == D1(seed).prepare(b, step, slack).groups
            d3 = Policy(seed, "D3").prepare(b, step, slack)
            assert tr.groups == d3.groups
            slow_reference(b, tr, d3)
            counts += tr.skipped
            ties += tr.parent_only
            for t, sites in tr.groups.items():
                for i, g, s in sites:
                    assert g == int(b.seeds[i]) and (t < int(b.depth[i])) == (s.phase=="active")
                    phases.add(s.phase)
                    deltas.add(s.delta)
    assert phases == {"active", "stable"} and deltas == {-5,-2,-1,1,2,5}
    assert counts[0] == 0 and min(counts[1:]) > 0 and ties > 0
    print("Independent oracle OK", counts, "predecessor-only", ties, flush=True)

def loss_test(b, o):
    x = b.inputs
    dst = b.target(8)
    d, a, p = dst
    keep = x.valid & ~x.source
    skip = torch.zeros((3,*keep.shape), device=d.device, dtype=torch.bool)
    torch.testing.assert_close(masked_loss(o,x,dst,skip,"D2"), round_loss(o,x,dst))
    idx = keep.nonzero()[:3]
    skip[torch.arange(3,device=d.device),idx[:,0],idx[:,1]] = True
    loss = masked_loss(o,x,dst,skip,"D2")
    r, v, k = keep & ~skip[0], keep & a & ~skip[1], keep & a & ~skip[2]
    expected = (F.binary_cross_entropy_with_logits(o.reach_logit[r],a[r].float())
        + F.cross_entropy(o.distance_logits[v],d[v].long())
        - ((o.pred_prob[k]*p[k]).sum(-1)+1e-8).log().mean())
    torch.testing.assert_close(loss, expected)
    gradients = torch.autograd.grad(loss,(o.reach_logit,o.distance_logits,o.pred_prob))
    for grad, valid in zip(gradients,(r,v,k)):
        assert not grad[~valid].any() and grad[valid].abs().max() > 0
    assert masked_loss(o,x,dst,~torch.zeros_like(skip),"D2") == 0
