"""Single-site frozen probes. All interventions are paired across arms using graph seeds."""
from collections import Counter, defaultdict
from pathlib import Path
import random

import numpy as np
import torch

from simulator import Graph, Trace, repair
from stage1_codebook_eval import write_csv
from stage1_data import collate
from stage1_eval import array, rate
from stage1_model import distance_decision


def intervention_sites(ex):
    """Sample one symmetric low/high pair and one progress-phase ghost per graph."""
    rng = random.Random(f"plan014-frozen-point/{ex.seed}")
    final = ex.distance[-1]
    values = set(map(int, final)) - {ex.base, -1}
    possible = {}
    for delta in (1, 2, 5):
        nodes = [v for v, d in enumerate(final) if int(d)-delta in values and int(d)+delta in values]
        if nodes:
            possible[delta] = nodes
    if not possible:
        raise ValueError(f"No symmetric in-graph donors for graph {ex.seed}")
    delta = rng.choice(list(possible))
    v = rng.choice(possible[delta])
    sites = {}
    for direction, sign in (("low", -1), ("high", 1)):
        value = int(final[v]) + sign * delta
        donor = rng.choice(np.flatnonzero(final == value).tolist())
        sites[direction] = (ex.depth, v, donor)

    # There is no unreachable vertex at H. Prefer a ghost still unreachable next step.
    times = [t for t in range(1, ex.depth) if (ex.distance[t] < 0).any()]
    if not times:
        raise ValueError(f"No progress-phase unreachable vertex for graph {ex.seed}")
    t = rng.choice(times[:-1] or times)
    target = rng.choice(np.flatnonzero(ex.distance[min(t+1, times[-1])] < 0).tolist())
    donor = rng.choice(np.flatnonzero(ex.distance[t] > ex.base).tolist())
    sites["ghost"] = (t, target, donor)
    return sites


def oracle(ex, t, node, value, window):
    """Whole-graph first agreement with the time-aligned, unperturbed oracle."""
    edges = tuple((int(u), v, int(w)) for v, incoming in enumerate(ex.neighbors)
                  for u, w in zip(incoming, ex.weights[v]) if u >= 0)
    graph = Graph(len(ex.neighbors), ex.source, ex.base, edges)
    reference = tuple(tuple(None if d < 0 else int(d) for d in row) for row in ex.distance)
    damaged = list(reference[t])
    damaged[node] = value
    result = repair(graph, Trace(reference, ()), t, tuple(damaged), "bellman", budget=window)
    if result.rho is None:
        raise ValueError(f"Persistent unreachable subgraph in graph {ex.seed}")
    return result.rho


def judge(output, batch, t):
    d, r, _ = batch.target(t)
    return ((output.reach_logit >= 0) == r) & (~r | (distance_decision(output) == d))


def first_hit(trajectory):
    hits = np.flatnonzero(trajectory)
    return int(hits[0]) + 1 if len(hits) else None


def observe_clean(model, batch, t_ghost, horizon, window):
    """Store two boundaries and compute clean paired controls once per graph."""
    saved = {}
    joint, attention = [], []
    for t, output in enumerate(model.rollout(batch.inputs, horizon + window), 1):
        joint.append(judge(output, batch, t))
        attention.append(output.self_attention)
        if t in (t_ghost, horizon):
            saved[t] = (output.state, array(distance_decision(output)), array(output.reach_logit >= 0))
    return saved, array(torch.stack(joint)), array(torch.stack(attention))


def clean_counts(clean, attn, valid, horizon, window):
    """Transitions from a correct terminal node to an incorrect one, without any intervention."""
    before = clean[horizon-1:horizon+window-1] & valid
    damaged = before & ~clean[horizon:horizon+window]
    return Counter(node_transitions=int(before.sum()), miscorrections=int(damaged.sum()),
                   attention_count=int(valid.sum()) * window,
                   attention_sum=float(attn[horizon:horizon+window][:, valid].sum(dtype=np.float64)))


def damaged_rollout(model, batch, state, t, window, nodes, donors, values, sync_h):
    x = batch.inputs
    rows = torch.arange(len(nodes), device=x.valid.device)
    target = (rows, torch.as_tensor(nodes, device=rows.device))
    d, r, h = state
    d, r = d.clone(), r.clone()
    d[target] = model.fields_from_distance(torch.as_tensor(values, device=rows.device)).to(d)
    r[target] = 1.
    if sync_h:
        h = h.clone()
        h[target] = state[2][rows, torch.as_tensor(donors, device=rows.device)]
    changed = (d[target] != state[0][target]).any(-1) | (r[target] != state[1][target])
    current = (d, r, h)
    layout = model._layout(x)
    trajectory = []
    for j in range(1, window + 1):
        result = model._step(x, current, layout)
        if j == 1:
            self_term = array(result.self_attention[target])
        trajectory.append(judge(result, batch, t+j))
        current = result.state
    return array(torch.stack(trajectory)), self_term, array(changed)


def probe_batch(model, examples, sites, device, controls, budgets):
    batch = collate(examples).to(device)
    horizon = examples[0].depth
    window = (3 * horizon + 1) // 2
    saved, clean, attn = observe_clean(model, batch, sites[0]["ghost"][0], horizon, window)
    valid = array(batch.inputs.valid & ~batch.inputs.source)
    controls.update(clean_counts(clean, attn, valid, horizon, window))
    for direction in ("low", "high", "ghost"):
        times, nodes, donors = zip(*(site[direction] for site in sites))
        t = times[0]
        state, guesses, reaches = saved[t]
        values = [int(ex.distance[t, donor]) for ex, donor in zip(examples, donors)]
        rhos = [oracle(ex, t, node, val, window) for ex, node, val in zip(examples, nodes, values)]
        for mode in (("fields", "fields_h") if model.config.arm == "C" else ("fields",)):
            trajectory, weights, changed = damaged_rollout(
                model, batch, state, t, window, nodes, donors, values, mode == "fields_h")
            good_graph = (trajectory | ~valid).all(axis=2)
            for i, ex in enumerate(examples):
                node, donor, new, rho = nodes[i], donors[i], values[i], rhos[i]
                before = clean[t-1, i]
                healthy_graph = bool(before[valid[i]].all())
                healthy_node = bool(before[node])
                effective = bool(changed[i])
                target_ok = trajectory[:, i, node]
                graph_ok = good_graph[:, i]
                hit = first_hit(graph_ok)
                clean_graph = clean[t:t+window, i][:, valid[i]].all(axis=1)
                delta = new - int(ex.distance[-1, node])
                if healthy_graph and effective:
                    for j in range(window):
                        remaining = j+1
                        relation = "lt" if remaining < rho else "eq" if remaining == rho else "gt"
                        bucket = budgets[direction, mode, abs(delta), remaining, relation]
                        bucket.update(n=1, node_hits=int(target_ok[j]), graph_hits=int(graph_ok[j]),
                                      clean_graph_hits=int(clean_graph[j]))
                yield dict(graph_seed=ex.seed, base=ex.base, H=horizon, phase="progress" if t<horizon else "fixed",
                           direction=direction, mode=mode, t=t, window=window, node=node,
                           true_current=int(ex.distance[t, node]), true_final=int(ex.distance[-1, node]),
                           true_next_reachable=int(ex.distance[t+1 if t<horizon else t, node] >= 0),
                           clean_decision=int(guesses[i, node]), clean_reached=int(reaches[i, node]),
                           injected_distance=new, delta_vs_final=delta, donor_node=donor,
                           donor_decision=int(guesses[i, donor]), donor_reached=int(reaches[i, donor]),
                           donor_correct=int(before[donor]), fields_changed=int(effective),
                           initial_node_ok=int(healthy_node), initial_graph_ok=int(healthy_graph),
                           clean_next_self=float(attn[t, i, node]), injected_next_self=float(weights[i]),
                           clean_next_node=int(clean[t, i, node]), next_node=int(target_ok[0]),
                           clean_end_graph=int(clean_graph[-1]), end_graph=int(graph_ok[-1]),
                           end_node=int(target_ok[-1]), first_node=first_hit(target_ok),
                           rho_oracle=rho, first_graph=hit,
                           extra_rounds=hit-rho if hit is not None else None,
                           censored_lower_bound=window+1-rho if hit is None else None,
                           node_by_R="".join(map(str, target_ok.astype(int))),
                           graph_by_R="".join(map(str, graph_ok.astype(int))))


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["direction"], row["mode"]].append(row)
    for (direction, mode), cases in groups.items():
        nodes = [r for r in cases if r["fields_changed"] and r["initial_node_ok"]]
        graphs = [r for r in nodes if r["initial_graph_ok"]]
        extra = [r["extra_rounds"] for r in graphs if r["extra_rounds"] is not None]
        result = dict(direction=direction, mode=mode, attempted=len(cases), eligible_nodes=len(nodes),
                      eligible_graphs=len(graphs), recovered_graphs=len(extra),
                      censored_graphs=len(graphs)-len(extra),
                      mean_extra_recovered=rate(sum(extra), len(extra)),
                      median_extra_recovered=float(np.median(extra)) if extra else None)
        for key in ("clean_next_node", "next_node", "end_node", "clean_end_graph", "end_graph",
                    "clean_next_self", "injected_next_self"):
            eligible = graphs if key.endswith("graph") else nodes
            total = sum(r[key] for r in eligible)
            result[key+"_sum"] = total
            result[key+"_mean"] = rate(total, len(eligible))
        yield result


@torch.inference_mode()
def run_injections(model, data, device, batch_size, out):
    """One paired set per graph. Write separate files under a run- and split-specific directory."""
    if not model.uses_codebook or data.split not in ("test_id", "depth20"):
        raise ValueError("frozen injection probes require codebook models on test_id or depth20")
    model.eval()
    groups = defaultdict(list)
    for ex in data:
        sites = intervention_sites(ex)
        groups[ex.depth, sites["ghost"][0]].append((ex, sites))
    controls = Counter()
    budgets = defaultdict(Counter)
    rows = []
    for group in groups.values():
        for i in range(0, len(group), batch_size):
            examples, sites = zip(*group[i:i+batch_size])
            rows.extend(probe_batch(model, examples, sites, device, controls, budgets))
    stratified = []
    for (direction, mode, delta, remaining, relation), counts in sorted(budgets.items()):
        stratified.append(dict(direction=direction, mode=mode, abs_delta_vs_final=delta,
                               R=remaining, R_vs_rho=relation, **counts,
                               node_rate=counts["node_hits"]/counts["n"],
                               graph_rate=counts["graph_hits"]/counts["n"],
                               clean_graph_rate=counts["clean_graph_hits"]/counts["n"]))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    controls["miscorrection_rate"] = rate(controls["miscorrections"], controls["node_transitions"])
    controls["self_mean"] = rate(controls["attention_sum"], controls["attention_count"])
    summary = list(summarize(rows))
    write_csv(out / "injection-cases.csv", rows, [])
    write_csv(out / "injection-summary.csv", summary, [])
    write_csv(out / "injection-by-budget.csv", stratified, ["direction", "mode", "abs_delta_vs_final",
              "R", "R_vs_rho", "n", "node_hits", "graph_hits", "clean_graph_hits", "node_rate",
              "graph_rate", "clean_graph_rate"])
    write_csv(out / "clean-control.csv", [dict(graphs=len(data), **controls)], [])
    return summary


def export_oracle_sites(cache, out):
    """Precompute the matched reference using only graph data, without model weights."""
    from stage1_data import CachedGraphs

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, summary = [], []
    for split in ("test_id", "depth20"):
        data = CachedGraphs(cache, split, wide=True)
        for ex in data:
            window = (3*ex.depth+1)//2
            for direction, (t, node, donor) in intervention_sites(ex).items():
                value = int(ex.distance[t, donor])
                rho = oracle(ex, t, node, value, window)
                rows.append(dict(split=split, graph_seed=ex.seed, base=ex.base, H=ex.depth,
                                 direction=direction, t=t, node=node, donor_node=donor,
                                 true_current=int(ex.distance[t, node]), true_final=int(ex.distance[-1, node]),
                                 true_next_reachable=int(ex.distance[min(t+1,ex.depth), node]>=0),
                                 injected_distance=value, delta_vs_final=value-int(ex.distance[-1,node]),
                                 window=window, rho_oracle=rho, oracle_recovered_by_window=int(rho<=window),
                                 oracle_rounds_beyond_window=max(0,rho-window)))
        for direction in ("low", "high", "ghost"):
            group = [r for r in rows if r["split"]==split and r["direction"]==direction]
            rhos = [r["rho_oracle"] for r in group]
            within = sum(r["oracle_recovered_by_window"] for r in group)
            summary.append(dict(split=split, direction=direction, graphs=len(group),
                                window_min=min(r["window"] for r in group), window_max=max(r["window"] for r in group),
                                rho_min=min(rhos), rho_median=float(np.median(rhos)),
                                rho_p90=float(np.quantile(rhos, .9)), rho_max=max(rhos),
                                oracle_recovered_by_window=within, oracle_beyond_window=len(group)-within,
                                oracle_within_rate=rate(within, len(group))))
    write_csv(out / "oracle-sites.csv", rows, [])
    write_csv(out / "oracle-summary.csv", summary, [])
    return summary
