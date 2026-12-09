"""CPU-only data audit and labeled dataset export for PLAN-014."""

import argparse
import csv
import json
import math
import os
import tempfile
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from statistics import median

from audit_metrics import repair_probe, tight_edge_weights, unit_edge_bfs
from graph_data import CANDIDATES, SPLITS, TARGET_RECIPROCAL_EDGE_FRACTION, sample_graph
from simulator import dijkstra, step


@contextmanager
def output_file(path):
    """Publish a complete file even if graph generation fails midway."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=path.parent, delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            yield handle
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def audit(sample):
    graph, trace = sample.graph, sample.trace
    final = trace.distances[-1]
    if dijkstra(graph) != final:
        raise ValueError("terminal distances disagree with Dijkstra")
    for t, (old, new) in enumerate(zip(trace.distances, trace.distances[1:]), 1):
        if step(graph, old, "bellman") != new:
            raise ValueError(f"Bellman operators disagree at t={t}")
        if new[graph.source] != graph.base:
            raise ValueError("source anchor changed")
        for v, d in enumerate(new):
            if v != graph.source and d is not None:
                if d <= graph.base or not trace.parents[t][v]:
                    raise ValueError(f"invalid reachable label at t={t}, v={v}")
    # Earliest round at the final distance = fewest hops of a shortest path.
    points = [(v, next(t for t, row in enumerate(trace.distances) if row[v] == d))
              for v, d in enumerate(final) if d is not None]
    mean_x = sum(x for x, _ in points) / len(points)
    mean_y = sum(y for _, y in points) / len(points)
    return (sum((x - mean_x) ** 2 for x, _ in points),
            sum((y - mean_y) ** 2 for _, y in points),
            sum((x - mean_x) * (y - mean_y) for x, y in points))


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def fractions(counts):
    total = sum(counts.values())
    return {key: ratio(value, total) for key, value in sorted(counts.items())}


def csv_row(row):
    return {k: json.dumps(v, separators=(",", ":")) if isinstance(v, (list, dict)) else v
            for k, v in row.items()}


def scan_split(name, split, start_seed, count, writer):
    totals = Counter()
    depth_hist, base_hist, indegree_hist, accepted_values = Counter(), Counter(), Counter(), Counter()
    tight_weights = Counter()
    repair_times = []
    min_nodes = min_degree = float("inf")
    max_nodes = max_degree = max_attempts = 0
    for seed in range(start_seed, start_seed + count):
        sample = sample_graph(split, seed, CANDIDATES[name])
        xx, yy, xy = audit(sample)
        graph, desc = sample.graph, sample.descriptors
        final = sample.trace.distances[-1]
        weights = tight_edge_weights(graph, final)
        correct, eligible = unit_edge_bfs(graph, final)
        probe = repair_probe(sample, split, seed)
        span = ratio(desc["distance_span"], sample.trace.H - 1)
        writer.writerow(csv_row(dict(recipe=name, split=split, seed=seed, base=graph.base,
                                     attempts=sample.attempts, **desc, span_per_update=span,
                                     shortest_edge_weight_counts=dict(weights),
                                     shortest_edge_weight_fractions=fractions(weights),
                                     unit_bfs_correct=correct, unit_bfs_total=eligible,
                                     unit_bfs_accuracy=ratio(correct, eligible), **probe)))
        tight_weights.update(weights)
        totals.update(unit_bfs_correct=correct, unit_bfs_total=eligible)
        if span is not None:
            totals.update(span_sum=span, span_graphs=1)
        if probe["rho_oracle"] is not None:
            repair_times.append(probe["rho_oracle"])
        for key in ("n", "edges", "revised_nodes", "reachable_non_source", "tied_nodes", "reciprocal_edges"):
            totals[key] += desc[key]
        totals.update(dict(xx=xx, yy=yy, xy=xy, attempts=sample.attempts))
        depth_hist[sample.trace.H] += 1
        base_hist[graph.base] += 1
        indegree_hist.update(map(len, graph.incoming))
        accepted_values.update(d for d in sample.trace.distances[-1] if d is not None)
        max_attempts = max(max_attempts, sample.attempts)
        min_nodes, max_nodes = min(min_nodes, graph.n), max(max_nodes, graph.n)
        min_degree = min(min_degree, desc["mean_indegree"])
        max_degree = max(max_degree, desc["mean_indegree"])
    revised = ratio(totals["revised_nodes"], totals["reachable_non_source"])
    indegree = totals["edges"] / totals["n"]
    mean_span = ratio(totals["span_sum"], totals["span_graphs"])
    repair_times.sort()
    n_probes = len(repair_times)
    over_budget = {r: sum(t > r for t in repair_times) for r in range(2, 7)}
    row = dict(recipe=name, split=split, graphs=count, nodes=totals["n"],
               n_range=[min_nodes, max_nodes], H_counts=dict(sorted(depth_hist.items())),
               revised_nodes=totals["revised_nodes"], reachable_non_source=totals["reachable_non_source"],
               revision_rate=revised, mean_indegree=indegree,
               graph_mean_indegree_range=[min_degree, max_degree],
               reciprocal_edge_fraction=ratio(totals["reciprocal_edges"], totals["edges"]),
               tie_fraction=ratio(totals["tied_nodes"], totals["reachable_non_source"]),
               index_depth_corr=ratio(totals["xy"], math.sqrt(totals["xx"] * totals["yy"])),
               max_attempts=max_attempts, total_attempts=totals["attempts"],
               mean_span_per_update=mean_span, span_graphs=totals["span_graphs"],
               shortest_edge_weight_counts=dict(tight_weights),
               shortest_edge_weight_fractions=fractions(tight_weights),
               unit_bfs_correct=totals["unit_bfs_correct"], unit_bfs_total=totals["unit_bfs_total"],
               unit_bfs_accuracy=ratio(totals["unit_bfs_correct"], totals["unit_bfs_total"]),
               rho_eligible_graphs=n_probes, rho_ineligible_graphs=count - n_probes,
               rho_median=median(repair_times) if n_probes else None,
               rho_p90=repair_times[math.ceil(0.9 * n_probes) - 1] if n_probes else None,
               rho_over_budget_counts=over_budget,
               rho_over_budget_rates={r: ratio(misses, n_probes) for r, misses in over_budget.items()},
               mean_indegree_gate=3 <= indegree <= 5,
               id_revision_gate=(revised is not None and 0.35 <= revised <= 0.60) if split == "id" else None,
               depth20_span_gate=(mean_span is not None and 1.5 <= mean_span <= 2.2)
               if split == "depth20" else None)
    detail = dict(base_counts=dict(sorted(base_hist.items())),
                  indegree_counts=dict(sorted(indegree_hist.items())),
                  final_distance_counts=dict(sorted(accepted_values.items())),
                  shortest_edge_weight_counts=dict(sorted(tight_weights.items())),
                  rho_histogram=dict(sorted(Counter(repair_times).items())))
    return row, detail


def compare_to_id(distributions, split):
    observed = distributions[split]
    baseline = distributions["id"]
    values = observed["final_distance_counts"]
    outside = sorted(values.keys() - baseline["final_distance_counts"].keys())
    counts = Counter(observed["indegree_counts"])
    reference = Counter(baseline["indegree_counts"])
    n_nodes, n_id_nodes = counts.total(), reference.total()
    tv = 0.5 * sum(abs(counts[d] / n_nodes - reference[d] / n_id_nodes)
                   for d in counts.keys() | reference.keys())
    return dict(indegree_tv_vs_id=tv, terminal_values_outside_observed_id=outside,
                terminal_value_count_outside_observed_id=sum(values[d] for d in outside),
                terminal_value_total=sum(values.values()),
                depth_values_within_observed_id=not outside if split.startswith("depth") else None)


def scan(args):
    # Compute in a scratch directory; publish only after every requested split succeeds.
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as temp:
        scratch = Path(temp)
        rows, details = [], {}
        columns = ["recipe", "split", "seed", "base", "attempts", "n", "H", "reachable_non_source",
                   "reachable_fraction", "revised_nodes", "revision_rate", "tied_nodes", "tie_fraction",
                   "edges", "mean_indegree", "max_indegree", "reciprocal_edges", "reciprocal_edge_fraction",
                   "distance_span", "span_per_update", "shortest_edge_weight_counts",
                   "shortest_edge_weight_fractions", "unit_bfs_correct", "unit_bfs_total",
                   "unit_bfs_accuracy", "rho_eligible_nodes", "rho_node", "rho_clean_value",
                   "rho_injected_value", "rho_oracle"]
        with (scratch / "instances.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            for recipe in args.recipes:
                details[recipe] = {}
                for split in SPLITS:
                    row, detail = scan_split(recipe, split, args.seed, args.count, writer)
                    rows.append(row)
                    details[recipe][split] = detail
        for row in rows:
            row.update(compare_to_id(details[row["recipe"]], row["split"]))
        with (scratch / "summary.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            for row in rows:
                writer.writerow(csv_row(row))
        report = dict(protocol="plan014-stage0-v2", seed_start=args.seed, samples_per_split=args.count,
                      recipes={name: asdict(CANDIDATES[name]) for name in args.recipes},
                      target_layered_reciprocal_fraction=TARGET_RECIPROCAL_EDGE_FRACTION,
                      verified_graph_cases=sum(row["graphs"] for row in rows),
                      checks=["heap_dijkstra", "bellman_vs_monotone_every_round",
                              "anchored_source_and_reachable_parents"],
                      numeric_probes={
                          "shift": "Paired ID topology and weights; set the source base to 100.",
                          "scale": "Disabled for the 1..5 edge-weight vocabulary. x2 introduces 6, 8, 10.",
                      },
                      metric_definitions={
                          "shortest_edge_weight_fractions": "Pooled directed tight edges. Count each "
                              "reachable (u,v) with final[u]+w=final[v] once, including all optimal ties.",
                          "unit_bfs_accuracy": "BFS from the anchored source over weight-1 edges only, "
                              "predicting base+hops. Exact distance hits / all reachable non-source nodes. "
                              "A node missed by this BFS is an incorrect prediction.",
                          "mean_span_per_update": "Equal-weight average over graphs with H>1 of "
                              "(max finite final distance - base)/(H-1). The numerator and depth maxima "
                              "may belong to different paths.",
                          "rho_oracle": "At H choose one uniform reachable non-source v with d[v]>base+1. "
                              "Draw a uniform integer from [base+1,d[v]-1]. Keep all other states clean. "
                              "Count exact pure Bellman rounds until the entire graph matches the final "
                              "reference. Graphs with no eligible node are recorded and excluded.",
                          "rho_quantiles": "One probe per eligible graph. Median uses the mean of the "
                              "middle pair for even counts. P90 takes rank ceil(0.90*N), one-based.",
                          "rho_over_budget_rates": "For each remaining budget R in 2..6, fraction of "
                              "eligible graph probes with rho>R (strict). All times are uncensored.",
                          "rho_sampling": "Random(plan014-repair-v2/{family}/{seed}), a stream independent "
                              "of graph generation. ID and its numeric shift share the same family.",
                          "indegree_tv_vs_id": "Half the L1 distance between the pooled node indegree "
                              "histograms of the split and its same-recipe ID sample.",
                          "terminal_value_count_outside_observed_id": "Finite terminal node values, "
                              "including the source, absent from the same-recipe empirical ID support.",
                      },
                      distributions=details)
        for recipe in args.recipes:
            selected = [row for row in rows if row["recipe"] == recipe]
            report.setdefault("depth_terminal_values_outside_observed_id", {})[recipe] = {
                row["split"]: row["terminal_values_outside_observed_id"]
                for row in selected if row["split"].startswith("depth")}
            report.setdefault("depth_indegree_total_variation_vs_id", {})[recipe] = {
                row["split"]: row["indegree_tv_vs_id"] for row in selected if row["split"].startswith("depth")}
            report.setdefault("width_indegree_total_variation_vs_id", {})[recipe] = next(
                row["indegree_tv_vs_id"] for row in selected if row["split"] == "width")
        (scratch / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for filename in ("instances.csv", "summary.csv", "audit.json"):
            os.replace(scratch / filename, args.out / filename)
    for row in rows:
        revision = row["revision_rate"]
        revision_text = "n/a" if revision is None else f"{revision:.3f}"
        print(f"{row['recipe']:8} {row['split']:8} graphs={row['graphs']} "
              f"revision={revision_text} indegree={row['mean_indegree']:.2f} "
              f"reciprocal={row['reciprocal_edge_fraction']:.3f}")


def generate(args):
    with output_file(args.out) as handle:
        for seed in range(args.seed, args.seed + args.count):
            sample = sample_graph(args.split, seed, CANDIDATES[args.recipe])
            audit(sample)
            graph = sample.graph
            row = dict(input=dict(n=graph.n, source=graph.source, base=graph.base, edges=graph.edges),
                       reference=dict(distances=sample.trace.distances, parents=sample.trace.parents),
                       audit=dict(protocol="plan014-stage0-v2", split=args.split, recipe=args.recipe, seed=seed,
                                  layer=sample.layer, attempts=sample.attempts, **sample.descriptors))
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scan_parser = commands.add_parser("scan", help="compare generator recipes")
    scan_parser.add_argument("--recipes", choices=CANDIDATES, nargs="+", default=list(CANDIDATES))
    generate_parser = commands.add_parser("generate", help="write JSONL instances with exact labels")
    generate_parser.add_argument("--recipe", choices=CANDIDATES, required=True)
    generate_parser.add_argument("--split", choices=SPLITS, required=True)
    for command in (scan_parser, generate_parser):
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--seed", type=int, default=14000, help="first graph seed (inclusive)")
        command.add_argument("--count", type=int, default=64, help="number of graphs per split/recipe")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    (scan if args.command == "scan" else generate)(args)


if __name__ == "__main__":
    main()
