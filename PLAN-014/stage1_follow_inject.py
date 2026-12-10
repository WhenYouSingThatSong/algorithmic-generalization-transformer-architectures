"""Frozen matched-amplitude follow-up on exactly the previously sampled |delta|=5 sites."""
from collections import defaultdict, deque
import csv
import io
from pathlib import Path
import random
import zipfile

import numpy as np
import torch

from stage1_codebook_eval import write_csv
from stage1_data import collate
from stage1_eval import array, rate
from stage1_frozen_inject import first_hit, intervention_sites, oracle
from stage1_model import distance_decision

DELTAS = (-5, -2, -1, 1, 2, 5)
ARCHIVE = Path(__file__).resolve().parent / "results-frozen-s1/evaluation/frozen-raw.zip"


def donor_map(ex, sites):
    """Preserve both original donors. Unmatched new amplitudes are fields-only."""
    _, node, low = sites["low"]
    final = ex.distance[-1]
    if int(final[node]) - int(final[low]) != 5:
        return None
    donors = {-5: low, 5: sites["high"][2]}
    for delta in (-2, -1, 1, 2):
        options = np.flatnonzero(final == int(final[node]) + delta).tolist()
        rng = random.Random(f"plan014-frozen-follow/{ex.seed}/{node}/{delta}")
        donors[delta] = rng.choice(options) if options else None
    return donors


def directed_hops(ex, node):
    """Directed edge count from the affected vertex, independent of edge weights."""
    outgoing = [[] for _ in ex.neighbors]
    for v, incoming in enumerate(ex.neighbors):
        for u in incoming:
            if u >= 0:
                outgoing[u].append(v)
    hops = np.full(len(outgoing), -1, dtype=int)
    hops[node] = 0
    todo = deque([node])
    while todo:
        u = todo.popleft()
        for v in outgoing[u]:
            if hops[v] < 0:
                hops[v] = hops[u] + 1
                todo.append(v)
    return hops


def continue_from(model, x, state, ids, nodes, values, donors, window):
    """Only change the selected node in rows with an eligible intervention."""
    d, r, h = state
    d, r = d.clone(), r.clone()
    target = (ids, nodes)
    d[target] = model.fields_from_distance(values).to(d)
    r[target] = 1
    if donors is not None:
        h = h.clone()
        h[target] = state[2][ids, donors]
    changed = (d[target] != state[0][target]).any(-1) | (r[target] != state[1][target])
    current = d, r, h
    layout = model._layout(x)
    distances, reaches = [], []
    for _ in range(window):
        output = model._step(x, current, layout)
        distances.append(distance_decision(output))
        reaches.append(output.reach_logit >= 0)
        current = output.state
    return array(torch.stack(distances)), array(torch.stack(reaches)), array(changed)


def describe(ex, key, donor, changed, clean, damaged, hops, rounds):
    """Joint reachability/distance correctness at the site and on the whole graph."""
    n = len(ex.neighbors)
    node = key["node"]
    final = ex.distance[-1]
    valid = np.arange(n) != ex.source
    d0, r0 = clean
    d, r = damaged
    clean_ok = r0 & (d0 == final)
    ok = r & (d == final)
    graph_ok = ok[:, valid].all(axis=1)
    site_ok = ok[:, node]
    window = len(d)
    new = clean_ok[1:] & ~ok & valid
    new[:, node] = False
    downstream = new & (hops > 0)
    radius = np.where(downstream, hops, 0).max(axis=1)
    first = first_hit(site_ok)
    for j in range(window):
        errors = np.flatnonzero(new[j])
        changes = [f"{v}:{int(final[v])}:{int(d[j,v])}:{int(r[j,v])}" for v in errors]
        rounds.append(dict(**key, R=j+1, t=ex.depth+j+1, true_distance=int(final[node]),
                           clean_distance=int(d0[j+1,node]), clean_reached=int(r0[j+1,node]),
                           injected_branch_distance=int(d[j,node]), injected_branch_reached=int(r[j,node]),
                           node_ok=int(site_ok[j]), graph_ok=int(graph_ok[j]),
                           clean_node_ok=int(clean_ok[j+1,node]), clean_graph_ok=int(clean_ok[j+1,valid].all()),
                           downstream_new=int(downstream[j].sum()), downstream_radius=int(radius[j]),
                           new_outside_directed_cone=int((new[j] & (hops < 0)).sum()),
                           new_errors_v_truth_pred_reach=" ".join(changes)))
    value = int(final[node])+key["delta"]
    return dict(**key, H=ex.depth, base=ex.base, window=window, true_final=int(final[node]),
                injected_distance=value, donor_node=donor,
                donor_correct=int(clean_ok[0,donor]) if donor is not None else None,
                initial_node_ok=int(clean_ok[0,node]), initial_graph_ok=int(clean_ok[0,valid].all()),
                clean_decision=int(d0[0,node]), clean_reached=int(r0[0,node]), fields_changed=int(changed),
                clean_next_node=int(clean_ok[1,node]), next_node=int(site_ok[0]),
                end_node=int(site_ok[-1]), end_graph=int(graph_ok[-1]),
                first_node=first, first_graph=first_hit(graph_ok),
                relapsed=int(not site_ok[first:].all()) if first else None,
                rho_oracle=oracle(ex, ex.depth, node, value, window),
                node_by_R="".join(map(str, site_ok.astype(int))),
                graph_by_R="".join(map(str, graph_ok.astype(int))),
                downstream_distinct=int(downstream.any(axis=0).sum()),
                downstream_peak=int(downstream.sum(axis=1).max()), max_radius=int(radius.max()),
                downstream_total=int(downstream.sum()), outside_directed_cone=int((new & (hops<0)).sum()))


def run_batch(model, group, device, split, rounds):
    selected = [(i, ex, sites["low"][1], donors) for i, (ex, sites) in enumerate(group)
                if (donors := donor_map(ex, sites)) is not None]
    if not selected:
        return
    batch = collate([ex for ex, _ in group]).to(device)
    x = batch.inputs
    H = group[0][0].depth
    window = (3*H+1)//2
    clean_d, clean_r = [], []
    for t, output in enumerate(model.rollout(x, H+window), 1):
        if t == H:
            saved = output.state
        if t >= H:
            clean_d.append(distance_decision(output))
            clean_r.append(output.reach_logit >= 0)
    clean_d, clean_r = array(torch.stack(clean_d)), array(torch.stack(clean_r))
    hops = {i: directed_hops(ex, node) for i, ex, node, _ in selected}
    for delta in DELTAS:
        for mode in (("fields", "fields_h") if model.config.arm == "C" else ("fields",)):
            sync = mode == "fields_h"
            rows = [row for row in selected if not sync or row[3][delta] is not None]
            if not rows:
                continue
            ids = torch.tensor([i for i, _, _, _ in rows], device=device)
            nodes = torch.tensor([v for _, _, v, _ in rows], device=device)
            values = torch.tensor([int(ex.distance[-1,v])+delta for _, ex, v, _ in rows], device=device)
            donors = torch.tensor([m[delta] for _, _, _, m in rows], device=device) if sync else None
            d, r, changes = continue_from(model, x, saved, ids, nodes, values, donors, window)
            for pos, (i, ex, node, donor_ids) in enumerate(rows):
                key = dict(split=split, graph_seed=ex.seed, node=node, direction="low" if delta<0 else "high",
                           mode=mode, delta=delta, abs_delta=abs(delta),
                           all_donors=int(None not in donor_ids.values()))
                n = len(ex.neighbors)
                yield describe(ex, key, donor_ids[delta], changes[pos],
                               (clean_d[:,i,:n], clean_r[:,i,:n]), (d[:,i,:n], r[:,i,:n]), hops[i], rounds)


def summarize(cases, arm):
    groups = defaultdict(list)
    for row in cases:
        groups[row["split"],row["mode"],row["delta"]].append(row)
    summary = []
    for (split, mode, delta), group in sorted(groups.items()):
        for condition in ("node_ok", "graph_ok", "node_ok_graph_bad"):
            eligible = [r for r in group if r["fields_changed"] and r["initial_node_ok"]]
            if condition == "graph_ok":
                eligible = [r for r in eligible if r["initial_graph_ok"]]
            if condition == "node_ok_graph_bad":
                eligible = [r for r in eligible if not r["initial_graph_ok"]]
            for subset in (("available", "all_donors") if arm == "C" else ("available",)):
                rows = eligible if subset=="available" else [r for r in eligible if r["all_donors"]]
                n = len(rows)
                hits = [r["first_node"] for r in rows if r["first_node"] is not None]
                result = dict(split=split, mode=mode, delta=delta, condition=condition, subset=subset,
                              attempted=len(group) if subset=="available" else sum(r["all_donors"] for r in group),
                              n=n, ever_recovered=len(hits), censored=n-len(hits),
                              median_R_recovered=float(np.median(hits)) if hits else None,
                              relapses=sum(r["relapsed"] or 0 for r in rows),
                              graphs_with_new_downstream=sum(r["downstream_distinct"]>0 for r in rows),
                              max_radius=max((r["max_radius"] for r in rows),default=None))
                for field in ("clean_next_node", "next_node", "end_node", "end_graph", "downstream_distinct",
                              "downstream_peak", "downstream_total", "max_radius", "outside_directed_cone"):
                    total = sum(r[field] for r in rows)
                    result[field+"_sum"] = total
                    result[field+"_mean"] = rate(total,n)
                summary.append(result)
    return summary


def match_history(cases, case, archive=ARCHIVE):
    """Compare the exact historical paired sites, including both recovery trajectories."""
    if not archive.exists() or not case:
        return None
    history = {}
    with zipfile.ZipFile(archive) as z:
        for split in ("test_id","depth20"):
            name = f"{case}/{split}/injection-cases.csv"
            if name not in z.namelist():
                return None
            with z.open(name) as fp:
                for row in csv.DictReader(io.TextIOWrapper(fp, encoding="utf8")):
                    if row["direction"] != "ghost" and abs(int(row["delta_vs_final"])) == 5:
                        history[split,int(row["graph_seed"]),row["mode"],row["direction"]] = row
    fields = ("node","donor_node","injected_distance","initial_node_ok","initial_graph_ok","fields_changed",
              "node_by_R","graph_by_R","rho_oracle","clean_next_node")
    checked = 0
    mismatches = 0
    for row in cases:
        if int(row["abs_delta"]) != 5:
            continue
        key = (row["split"],int(row["graph_seed"]),row["mode"],row["direction"])
        if key not in history:
            raise ValueError(f"Extra or duplicate historical site: {key}")
        old = history.pop(key)
        diffs = [f for f in fields if str(row[f]) != old[f]]
        row["historical_mismatch_fields"] = " ".join(diffs)
        checked += 1
        mismatches += bool(diffs)
    if history:
        raise ValueError("Historical |delta|=5 sites missing from follow-up")
    return checked, mismatches


def verify_original(out, cell, seed):
    """Fail closed on a missing or changed original site, donor or recovery path."""
    out = Path(out)
    with (out/"injection-cases.csv").open(encoding="utf8", newline="") as stream:
        cases = list(csv.DictReader(stream))
    result = match_history(cases, f"{cell}-s{seed}")
    if result is None:
        raise ValueError(f"Original frozen archive entry missing for {cell} seed {seed}")
    checked, mismatches = result
    if not checked or mismatches:
        samples = [(r["split"],r["graph_seed"],r["mode"],r["delta"],r["historical_mismatch_fields"])
                   for r in cases if r.get("historical_mismatch_fields")]
        raise ValueError(f"Historical probes differ: {mismatches}/{checked}; examples {samples[:5]}")
    md = out/"injection.md"
    if md.is_file():
        md.write_text(md.read_text(encoding="utf8").replace(
            "本次未加载历史逐例文件，±5 逐例一致性未核对。",
            f"与原始冻结报告逐例核对了 {checked} 条 ±5 的站点、供体、注入前状态及逐轮恢复序列。全部一致。"), encoding="utf8")
    return checked


def markdown(summary):
    lines = ["### 同图同点的正负距离扰动", "",
             "沿用原 ±5 站点、H 轮和同一条干净轨迹，硬写入指定整数码与可达位 1。观察窗为向上取整的 1.5H 轮。"
             "fields 保留隐藏态。C 的 fields_h 同时移入同图同轮真值等于注入值的非源节点隐藏态，"
             "±5 沿用原供体，其他幅度若缺供体则该次同步干预缺测。供体自身是否预测正确见逐例表。",
             "", "表内分母为注入前目标点可达性与距离都正确且字段实改的图。图对列以其中整图联合正确者为分母。"
             "下游新增错点按同轮干净分支正确、干预分支错误的可达后继计数，排除源点和注入点。"
             "传播半径为这些点距注入点的最大有向无权最短跳数，空集取 0。", ""]
    lines.extend(["本次未加载历史逐例文件，±5 逐例一致性未核对。", ""])
    lines.extend(["| 划分 | 模式 | Δ | 次轮目标恢复/点对 | 末轮目标恢复/点对 | 次轮目标恢复/图对 | 有下游新增错点图数 | 最大半径 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for r in summary:
        if r["condition"] != "node_ok" or r["subset"] != "available":
            continue
        g = next(x for x in summary if x["condition"]=="graph_ok" and
                 all(x[k]==r[k] for k in ("split","mode","delta","subset")))
        lines.append(f'| {r["split"]} | {r["mode"]} | {r["delta"]:+} | {r["next_node_sum"]}/{r["n"]} | '
                     f'{r["end_node_sum"]}/{r["n"]} | {g["next_node_sum"]}/{g["n"]} | '
                     f'{r["graphs_with_new_downstream"]} | {r["max_radius"] if r["n"] else "—"} |')
    lines.extend(["", "0/0 表示无合格样本。汇总表另列点对但图错分层、窗内首次恢复与删失数。"
                  "C 跨模式、跨幅度比较请使用 all_donors 六档共同供体子集。逐轮表里的新增错点按 节点:真值:预测:预测可达位 记录。", ""])
    return "\n".join(lines)


@torch.inference_mode()
def run_inject_follow(model, data, device, batch_size, out):
    out = Path(out)
    model.eval()
    cases, rounds = [], []
    for split in ("test_id","depth20"):
        groups = defaultdict(list)
        for ex in data[split]:
            sites = intervention_sites(ex)
            # Keep old padding and batch composition for the |delta|=5 comparison.
            groups[ex.depth, sites["ghost"][0]].append((ex,sites))
        for group in groups.values():
            for start in range(0, len(group), batch_size):
                cases.extend(run_batch(model, group[start:start+batch_size], device, split, rounds))
    summary = summarize(cases, model.config.arm)
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out/"injection-cases.csv", cases, ["split","graph_seed","node"])
    write_csv(out/"injection-rounds.csv", rounds, ["split","graph_seed","node","R"])
    write_csv(out/"injection-summary.csv", summary, ["split","mode","delta","condition","subset","n"])
    (out/"injection.md").write_text(markdown(summary), encoding="utf8")
    return summary
