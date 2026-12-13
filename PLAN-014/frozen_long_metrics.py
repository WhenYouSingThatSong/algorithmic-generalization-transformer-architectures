"""Graph-relative long-run metrics. All node ids refer to the original cached graph."""
from collections import Counter, defaultdict

import numpy as np

from frozen_long_trace import CUTS, WINDOWS, check


def structure(ex):
    n, s = len(ex.neighbors), ex.source
    u, w = ex.neighbors, ex.weights
    valid = u >= 0
    d = ex.distance[-1]
    cost = np.where(valid, d[u]+w, 10000)
    best = cost == d[:, None]
    gap = np.where(cost > d[:, None], cost-d[:, None], 10000).min(1)
    graph = np.full((n, n), 10000, np.int32)
    v, k = np.nonzero(valid)
    graph[u[v, k], v] = 1
    reciprocal = (graph.T + graph == 2).any(1)
    # Keep the diagonal initially infinite to measure nonempty directed cycles.
    for i in range(n):
        np.minimum(graph, graph[:, i, None]+graph[i, None, :], out=graph)
    changed = ex.distance[1:] != ex.distance[:-1]
    return dict(indegree=valid.sum(1), outdegree=np.bincount(u[valid], minlength=n),
                reciprocal=reciprocal.astype(int), cycle=np.where(graph.diagonal() < 10000, graph.diagonal(), -1),
                hops=graph[s], best_hops=(ex.distance == d).argmax(0), parents=best.sum(1),
                gap=np.where(gap < 10000, gap, -1), revisions=changed.sum(0)-1,
                last_revision=np.where(changed, np.arange(1, ex.depth+1)[:, None], 0).max(0),
                base=np.full(n, ex.base // 20 * 20), H=np.full(n, ex.depth))


def read_graph(ex, raw):
    """Raw parent slot is zero-based. Clamp source only for recurrent references."""
    g, r, slot = raw[:, :len(ex.neighbors)].transpose(2, 0, 1)
    g, r = g.astype(np.int16), r.astype(bool)
    g[:, ex.source], r[:, ex.source] = ex.base, True
    steps = np.minimum(np.arange(1, len(g)+1), ex.depth)
    truth = ex.distance[steps]
    ok = (r == (truth >= 0)) & ((truth < 0) | (g == truth))
    legal = (ex.parent_bits[steps] & (1 << slot)) != 0
    return g, r, truth, ok, legal


def incoming(mask, ex, slots=None):
    edges = ex.neighbors >= 0 if slots is None else slots
    return (mask[:, ex.neighbors] & edges).any(-1)


def local(ex, g, r, truth, ok):
    """One-hop reference on the preceding prediction, not rolled oracle predictions."""
    prev = np.vstack((ex.distance[0], np.where(r[:-1], g[:-1], -1)))
    d = prev[:, ex.neighbors]
    candidates = np.where((d >= 0) & (ex.neighbors >= 0), d+ex.weights, 10000)
    oracle = candidates.min(-1)
    relaxed = np.minimum(np.where(prev >= 0, prev, 10000), oracle)
    pred = np.where(r, g, 10000)
    expected = np.where(truth >= 0, truth, 10000)
    bad = np.vstack((np.zeros_like(ok[:1]), ~ok[:-1]))
    one = incoming(bad, ex)
    two = incoming(one, ex)
    slots = (ex.parent_bits[np.minimum(np.arange(1, len(ok)+1), ex.depth), :, None]
             & (1 << np.arange(ex.neighbors.shape[1]))) != 0
    tight = incoming(bad, ex, slots)
    return dict(prev_bad=bad, one=one, two=two, tight=tight,
                oracle_err=oracle != expected, relaxed_err=relaxed != expected,
                match_bellman=pred == oracle, match_relax=pred == relaxed,
                both_algorithms_right=(oracle == expected) & (relaxed == expected))


def first(mask):
    return np.where(mask.any(0), mask.argmax(0)+1, 0)


def duration(ok):
    indices = np.arange(1, len(ok)+1)[:, None]
    return indices - np.maximum.accumulate(np.where(ok, 0, indices), 0)


def period(a):
    """Smallest period 1..8 with at least four copies in the final 32 observations."""
    out = np.zeros(a.shape[1:], np.uint8)
    if len(a) >= 32:
        for k in range(1, 9):
            same = (a[-32+k:] == a[-32:-k]).all(0)
            out[(out == 0) & same] = k
    return out


def histories(ok):
    """Row 0 is H. Zero offset in first_* denotes an event not seen after H."""
    j = np.arange(1, len(ok))[:, None]
    broken = first(~ok[1:])
    fixed = first(~ok[:-1] & ok[1:])
    relapse = first((j > fixed) & (fixed > 0) & ~ok[1:])
    result = dict(n=np.ones(ok.shape[1], int), held=ok.all(0), ever=ok[1:].any(0),
                  final=ok[-1], correct_rounds=ok[1:].sum(0), longest=duration(ok[1:]).max(0),
                  last20=ok[-20:].all(0), first_break=broken, first_fix=fixed, relapse=relapse,
                  ever_fixed=fixed > 0, ever_relapsed=relapse > 0)
    for k in (10, 50):
        observable = (fixed > 0) & (fixed+k <= len(ok))
        result[f"observed{k}"] = observable
        result[f"held{k}"] = observable & ((relapse == 0) | (relapse >= fixed+k))
        result[f"censored{k}"] = (fixed > 0) & ~observable
    return result


def episodes(ex, g, r, truth, ok):
    """One integer table for all error runs. End is inclusive, 0 means censored."""
    wrong = (~ok).T
    wrong[ex.source] = False
    v, start = np.nonzero(wrong & ~np.pad(wrong[:, :-1], ((0, 0), (1, 0))))
    v2, end = np.nonzero(wrong & ~np.pad(wrong[:, 1:], ((0, 0), (0, 1))))
    check(np.array_equal(v, v2), "unmatched episode ends")
    return np.column_stack((v, start+1, end+1, np.where(end+1 == len(ok), 0, end+2),
                            g[start, v], r[start, v], truth[start, v], g[end, v], r[end, v],
                            truth[end, v])).astype(np.int16)


def evolution(g, r, truth, ok, legal, ctx):
    """All rows relative to H. Transition matrices start at H+1."""
    err = g-truth
    ae = abs(err)
    prev, now = ok[:-1], ok[1:]
    ww = ~prev & ~now
    switch = r[:-1] != r[1:]
    stay = (g[1:] == g[:-1]) | ~r[1:]
    alter = ww & ~switch & ~stay
    new = prev & ~now
    out = dict(correct=ok, distance=g == truth, pred=legal, signed=err,
               absolute=ae, within1=ae <= 1, within2=ae <= 2, over5=ae > 5, missed=~r)
    # Distance-only columns above include predicted unreachable nodes, matching history.
    for name, cond in dict(plus1=err == 1, minus1=err == -1, plus2=err == 2,
                           minus2=err == -2, high=err > 2, low=err < -2).items():
        out[name] = cond & r
    trans = dict(cc=prev & now, cw=new, wc=~prev & now, ww=ww, ww_switch=ww & switch,
                 ww_same=ww & stay & ~switch, closer=alter & (ae[1:] < ae[:-1]),
                 farther=alter & (ae[1:] > ae[:-1]), opposite=alter & (ae[1:] == ae[:-1]),
                 flip=~stay | switch, new_missed=new & ~r[1:])
    for name in ("plus1", "minus1", "plus2", "minus2", "high", "low"):
        mask = out[name]
        trans["new_"+name] = new & mask[1:]
        trans["persist_"+name] = mask[:-1] & mask[1:]
        trans["grow_"+name] = mask[:-1] & r[1:] & (ae[1:] > ae[:-1])
    for name, value in ctx.items():
        trans[name] = value[1:]
        trans["new_"+name] = new & value[1:]
    trans["new_clean2"] = new & ~ctx["one"][1:] & ~ctx["two"][1:]
    trans["err_outside_bellman"] = ~now & ~ctx["oracle_err"][1:]
    trans["err_outside_relax"] = ~now & ~ctx["relaxed_err"][1:]
    age = duration(~ok)[:-1]
    for label, cond in (("1", age == 1), ("2_5", (age >= 2) & (age <= 5)),
                        ("6_20", (age >= 6) & (age <= 20)), ("gt20", age > 20)):
        trans["age_"+label] = cond
        trans["fixed_"+label] = cond & now
    return out, trans


def advancement(ex, g, r, truth, ok, ctx, totals):
    h = ex.depth
    prev = ex.distance[:h]
    target = truth[:h]
    old = np.vstack((prev[0], np.where(r[:h-1], g[:h-1], -1)))
    revised = (prev >= 0) & (target < prev)
    change = (ex.parent_bits[1:] != ex.parent_bits[:-1])
    incoming_cost = prev[:, ex.neighbors]
    costs = np.where((incoming_cost >= 0) & (ex.neighbors >= 0), incoming_cost+ex.weights, 10000)
    costs.sort(-1)
    gap = costs[..., 1]-costs[..., 0]
    masks = dict(new=(prev < 0) & (target >= 0), revised=revised,
                 temporary=(prev == target) & (prev >= 0) & (target != truth[-1]),
                 settled_final=(prev == target) & (target == truth[-1]))
    adjacent = incoming(np.vstack((np.zeros_like(revised[:1]), revised[:-1])), ex)
    local_ok = ~ctx["one"][:h] & ~ctx["prev_bad"][:h] & ~ctx["two"][:h]
    held = (old == g[:h]) & r[:h] & (old >= 0)
    same_next = (g[1:h+1] == target) & r[1:h+1]
    for kind, mask in masks.items():
        mask[:, ex.source] = False
        for field, values in (("all", np.zeros_like(prev)), ("clean_inputs", local_ok),
                              ("parent_change", change), ("gap", np.minimum(gap, 6)),
                              ("adjacent_revision", adjacent), ("drop", np.where(revised, prev-target, 0))):
            for val in np.unique(values[mask]):
                pick = mask & (values == val)
                delayed = pick & ~ok[:h] & (truth[1:h+1] == target)
                totals[kind, field, int(val)].update(n=int(pick.sum()), hits=int(ok[:h][pick].sum()),
                    held=int(held[pick].sum()), eligible_lag=int(delayed.sum()),
                    lag1=int(same_next[delayed].sum()), missed=int((~r[:h][pick]).sum()))


def describe(ex, raw, extra, buckets, updates, slices, events, tracks):
    # Use graph-local arrays. Never score padded slots or the source.
    h = ex.depth
    g, r, truth, ok, legal = read_graph(ex, raw[:h+extra])
    ix = np.arange(g.shape[1]) != ex.source
    ctx = local(ex, g, r, truth, ok)
    advancement(ex, g, r, truth, ok, ctx, updates)
    # Keep absolute time and graph-relative time together, including the moving target phase.
    good = (truth >= 0) & ix
    absolute = np.stack((np.full(len(g), ix.sum()), good.sum(1),
                         (good & (g == truth)).sum(1), ok[:, ix].sum(1),
                         (good & legal).sum(1), ok[:, ix].all(1)), axis=1)
    buckets["absolute"][h] += absolute
    events[str(ex.seed)] = episodes(ex, g, r, truth, ok)
    post = (slice(h-1, None), ix)
    post_ok = ok[post]
    obs, tr = evolution(g[post], r[post], truth[post], post_ok, legal[post],
                        {k: v[post] for k, v in ctx.items()})
    counts = buckets["counts"]
    counts["nodes"] += ix.sum()
    counts["graph_acc_sum"] += post_ok.mean(1)
    counts["graph_exact"] += post_ok.all(1)
    counts["H_exact_broken"] += ~post_ok.all(1) & post_ok[0].all()
    counts["through_H_exact"] += int(ok[:h].all())
    counts["through_H_first_lost"] += (ok[:h].all() & ~np.logical_and.accumulate(post_ok.all(1)))
    for key, val in obs.items():
        counts[key] += val.sum(1)
    for key, val in tr.items():
        counts[key] += np.r_[0, val.sum(1)]
    # Count repeated onsets separately from continued occupancy. Previous-neighbor
    # coincidence is descriptive, even when an incoming edge is optimal.
    for name, sign in (("plus1",1), ("minus1",-1)):
        same = (g-truth == sign) & r
        new = tr["new_"+name]
        counts["repeat_"+name] += np.r_[0, (new & np.maximum.accumulate(obs[name][:-1], 0)).sum(1)]
        around = incoming(same[h-1:-1], ex)[:,ix]
        counts["adjacent_"+name] += np.r_[0, (new & around).sum(1)]
    hist = buckets["hist"]
    width = hist.shape[1]
    indices = np.arange(extra+1)[:, None]*width + obs["absolute"]
    hist += np.bincount(indices.ravel(), minlength=hist.size).reshape(hist.shape)
    summary = histories(post_ok)
    summary.update(through_H=ok[:h, ix].all(0), first_before=first(~ok[:h, ix]),
                   onsets=tr["cw"].sum(0), fixes=tr["wc"].sum(0))
    state = np.where(r[post], g[post], -1)
    p = period(state)
    summary["period"] = p
    tracks[str(ex.seed)] = np.column_stack(list(summary.values())).astype(np.int32)
    buckets["fields"] = list(summary)
    graph_period = 0
    if len(state) >= 32:
        graph_period = next((i for i in range(1, 9) if
                             np.array_equal(state[-32+i:], state[-32:-i])), 0)
    buckets["graphs"].append(dict(graph=ex.seed, H=h, b=ex.base, n=int(ix.sum()),
                                  through_H=int(ok[:h].all()), H_wrong=int((~post_ok[0]).sum()),
                                  first_lost=int(first(~post_ok[1:].all(1)[:, None])[0]),
                                  terminal_wrong=int((~post_ok[-1]).sum()), output_period=graph_period))
    for key in ("through_H", "held", "ever_fixed", "ever_relapsed", "longest", "correct_rounds",
                "observed10", "observed50", "held10", "held50", "censored10", "censored50"):
        buckets["history"][key] += int(summary[key].sum())
    buckets["history"]["through_H_lost"] += int((summary["through_H"] & ~summary["held"]).sum())
    buckets["history"]["H_ok"] += int(post_ok[0].sum())
    buckets["history"]["H_bad"] += int((~post_ok[0]).sum())
    buckets["history"]["end_new"] += int((post_ok[0] & ~post_ok[-1]).sum())
    buckets["history"]["end_never_fixed"] += int((~post_ok.any(0)).sum())
    buckets["history"]["end_relapsed"] += int((~post_ok[0] & post_ok.any(0) & ~post_ok[-1]).sum())
    for k in range(9):
        buckets["history"][f"period{k}"] += int((p == k).sum())
    for key, values in structure(ex).items():
        vals = values[ix]
        for value in np.unique(vals):
            pick = vals == value
            c = slices[key, int(value)]
            c.update(n=int(pick.sum()), graphs=1, H_ok=int(post_ok[0, pick].sum()),
                     held=int(summary["held"][pick].sum()), fixed=int(summary["ever_fixed"][pick].sum()),
                     lost=int(tr["cw"][:, pick].sum()), corrected=int(tr["wc"][:, pick].sum()),
                     preceding_correct=int(post_ok[:-1, pick].sum()), observations=int(pick.sum())*extra)
            for t in CUTS:
                if t <= extra:
                    c[f"at_{t}"] += int(post_ok[t, pick].sum())


def aggregate(examples, traces, extra, folder, mode):
    buckets = dict(absolute={h: np.zeros((h+extra, 6), np.int64) for h in {e.depth for e in examples}},
                   counts=defaultdict(lambda: np.zeros(extra+1, np.int64)),
                   hist=np.zeros((extra+1, 144), np.int64), graphs=[], history=Counter())
    buckets["counts"]["graph_acc_sum"] = np.zeros(extra+1)
    updates, slices = defaultdict(Counter), defaultdict(Counter)
    events, tracks = {}, {}
    for ex in examples:
        describe(ex, traces[str(ex.seed)], extra, buckets, updates, slices, events, tracks)
    np.savez_compressed(folder/f"{mode}-episodes.npz", **events)
    np.savez_compressed(folder/f"{mode}-nodes.npz", columns=buckets["fields"], **tracks)
    c = buckets["counts"]
    n = c["nodes"]
    check(np.all(c["correct"][1:] == c["correct"][:-1]+c["wc"][1:]-c["cw"][1:]), "transition totals")
    check(np.all(c["ww"] == sum(c[key] for key in ("ww_same", "ww_switch", "closer", "farther", "opposite"))),
          "wrong-to-wrong breakdown")
    h = buckets["history"]
    check(sum(h["end_"+k] for k in ("new", "never_fixed", "relapsed")) == n[-1]-c["correct"][-1],
          "endpoint origins")
    hist = buckets["hist"].cumsum(1)
    check(np.all(hist[:,-1] == n), "histogram coverage")
    check(np.all((c["cc"]+c["cw"]+c["wc"]+c["ww"])[1:] == n[1:]), "transition coverage")
    check(np.all(sum(c["new_"+k] for k in ("plus1","minus1","plus2","minus2","high","low","missed"))
                 == c["cw"]), "signed onset groups")
    for q in (50, 90, 95, 99, 100):
        c[f"abs_q{q}"] = (hist*100 >= q*n[:, None]).argmax(1)
    c["graph_mean_wrong"] = (n-c["correct"])/len(examples)
    c["graph_mean_accuracy"] = c.pop("graph_acc_sum")/len(examples)
    c["graphs"] = np.full_like(n, len(examples))
    c["previous_correct"] = np.r_[0, c["correct"][:-1]]
    c["previous_wrong"] = np.r_[0, (n-c["correct"])[:-1]]
    rows = [dict(offset=i, **{k: v[i].item() for k,v in c.items()}) for i in range(extra+1)]
    windows = []
    for start, stop in WINDOWS:
        if stop > extra:
            continue
        ix = slice(start, stop+1)
        acc = (c["distance"]/n)[ix]
        windows.append(dict(start=start, stop=stop, average=acc.mean(), worst=acc.min(),
                            worst_at=start+acc.argmin(), end=acc[-1], change=acc[-1]-acc[0],
                            **{k: c[k][ix].sum() for k in
                               ("distance", "nodes", "correct", "cc", "cw", "wc", "ww",
                                "previous_correct", "previous_wrong")}))
    absolute = [dict(H=depth, t=j, offset=j-depth, nodes=x[0], distance_nodes=x[1],
                     distance=x[2], correct=x[3], pred=x[4], graph_exact=x[5])
                for depth, seq in sorted(buckets["absolute"].items()) for j,x in enumerate(seq,1)]
    return dict(rounds=rows, absolute=absolute, windows=windows, history=[dict(h)],
                advancement=[dict(state=a, feature=b, value=v, **row) for (a,b,v),row in updates.items()],
                slices=[dict(feature=f, value=v, **row) for (f,v),row in slices.items()],
                graphs=buckets["graphs"])


def paired(examples, left, right, extra):
    """Pair identical graph/node keys across two independently trained arms."""
    sums = defaultdict(Counter)
    graphs = []
    for ex in examples:
        sid, ix = str(ex.seed), np.arange(len(ex.neighbors)) != ex.source
        g, r, d, a, _ = read_graph(ex, left[sid])
        f, s, _, b, _ = read_graph(ex, right[sid])
        j = ex.depth-1
        v, w = a[j], b[j]
        both_bad = ~v & ~w
        local_ok = lambda x: ~incoming(~x[None], ex)[0]
        groups = dict(all=ix, both_ok=v & w, both_bad=both_bad, left_only=v & ~w, right_only=w & ~v,
                      same_wrong=both_bad & (r[j] == s[j]) & (~r[j] | (g[j] == f[j])),
                      same_direction=both_bad & r[j] & s[j] & (np.sign(g[j]-d[j]) == np.sign(f[j]-d[j])),
                      both_bad_clean_inputs=both_bad & local_ok(v) & local_ok(w),
                      through_H=a[:j+1].all(0) & b[:j+1].all(0))
        sides = [a[j:j+extra+1], b[j:j+extra+1]]
        same = np.all(a[:j+1] & b[:j+1], axis=1)
        eligible = (ex.distance[1:] < ex.distance[:-1]) & (ex.distance[:-1] >= 0)
        prior = np.vstack((np.ones(len(ix), bool), a[:j] & b[:j]))
        neighbors = incoming(~prior, ex)
        matched = eligible & prior & ~neighbors & ~incoming(neighbors, ex) & ix
        for k in CUTS:
            if not 0 < k <= extra:
                continue
            graph = dict(graph=ex.seed, offset=k, n=int(ix.sum()), clean_through_H=int(same.all()))
            for name, mask in groups.items():
                mask = mask & ix
                c = sums[k, name]
                c.update(n=int(mask.sum()), graphs=int(mask.any()))
                for label, side in zip(("left", "right"), sides):
                    hist = histories(side[:k+1, mask])
                    c.update({label+"_"+key:int(val.sum()) for key,val in hist.items()
                              if key not in ("n","first_break","first_fix","relapse")
                              and (key != "last20" or k >= 20)})
                    if name == "all":
                        graph[label] = int(hist["final"].sum())
            graphs.append(graph)
        c = sums[-1, "common_clean_two_hop_revision"]
        c.update(n=int(matched.sum()), graphs=int(matched.any()),
                 left_final=int(a[:j+1][matched].sum()), right_final=int(b[:j+1][matched].sum()))
    rows = []
    for (k, name), c in sums.items():
        if name == "all":
            parts = [sums[k, group] for group in ("both_ok","both_bad","left_only","right_only")]
            for field in ("n","left_final","right_final"):
                check(c[field] == sum(item[field] for item in parts), f"{field} pair accounting")
        rows.append(dict(offset=k, group=name, delta=c["right_final"]-c["left_final"], **c))
    return rows, graphs
