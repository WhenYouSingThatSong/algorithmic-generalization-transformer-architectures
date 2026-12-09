"""Audit the complete wide-base cache against exact path algorithms and class coverage."""

import argparse
import json
from collections import Counter
from dataclasses import fields
from pathlib import Path

import numpy as np

from simulator import Graph, dijkstra
from stage0 import output_file
from stage1_data import (CachedGraphs, DEFAULT_CACHE, GraphInputs, SEED_START, WIDE_CACHE,
                         WIDE_BASE_RULE, WIDE_FORMAT, make_example, wide_base)


COUNTS = dict.fromkeys(SEED_START, 500)
COUNTS.update(train=20_000, val_id=1_000)
DEFAULT_OUT = Path(__file__).parent / "stage1-smoke" / "wide-codebook" / "cache-audit.json"
INPUT_FIELDS = ("valid", "source", "base", "neighbors", "weights", "edge_mask")
HISTOGRAMS = ("terminal_nodes", "unique_nodes_ever", "unique_nodes_before_terminal",
              "first_reached_nodes", "node_rounds")


def require(test, message):
    if not test:
        raise ValueError(message)


def verify_translation(reference, translated):
    require(reference.seed == translated.seed and reference.source == translated.source
            and reference.depth == translated.depth and reference.revision_rate == translated.revision_rate
            and reference.tie_fraction == translated.tie_fraction, "paired graph metadata differs")
    for name in ("neighbors", "weights", "parent_bits"):
        require(np.array_equal(getattr(reference, name), getattr(translated, name)),
                f"paired {name} differs")
    expected = np.where(reference.distance >= 0,
                        reference.distance + (translated.base - reference.base), -1)
    require(np.array_equal(translated.distance, expected), "paired finite distance or reach differs")


def verify_trace(ex):
    d, src = ex.distance, ex.source
    n = len(ex.neighbors)
    valid = ex.neighbors >= 0
    require(np.array_equal(valid, ex.weights != 0) and np.all(ex.weights[valid] <= 5)
            and np.all(ex.neighbors[valid] < n) and np.all(ex.neighbors[~valid] == -1),
            "invalid or misaligned padded edge")
    require(np.all(d >= -1) and d[0, src] == ex.base and (d[0] >= 0).sum() == 1
            and np.all(d[:, src] == ex.base), "initial state or source anchor differs")
    v, k = np.nonzero(valid)
    edges = zip(ex.neighbors[v, k].tolist(), v.tolist(), ex.weights[v, k].tolist())
    graph = Graph(n, src, ex.base, tuple(edges))
    final = np.array([-1 if value is None else value for value in dijkstra(graph)])
    require(np.array_equal(final, d[-1]), "final Dijkstra distance differs")

    # Calculate both Bellman operators from the cached prior state for every t=1..H.
    infinity = np.iinfo(np.int32).max // 2
    prior = np.where(d[:-1] >= 0, d[:-1].astype(np.int32), infinity)
    incoming = prior[:, np.maximum(ex.neighbors, 0)]
    candidates = np.where(valid & (incoming < infinity), incoming + ex.weights, infinity)
    pure = candidates.min(axis=-1)
    pure[:, src] = ex.base
    monotone = np.minimum(prior, pure)
    expected = np.where(d[1:] >= 0, d[1:].astype(np.int32), infinity)
    require(np.array_equal(pure, expected) and np.array_equal(monotone, expected),
            "cached state differs from pure or monotone Bellman")
    tight = (candidates == expected[..., None]) & (expected[..., None] < infinity)
    tight[:, src] = False
    bits = (tight * (1 << np.arange(ex.neighbors.shape[1]))).sum(axis=-1)
    require(not ex.parent_bits[0].any() and np.array_equal(ex.parent_bits[1:], bits),
            "predecessor set differs from tight incoming edges")
    stable = np.all(d[1:] == d[:-1], axis=1)
    require(stable[-1] and not stable[:-1].any(), "H must be first fixed round")
    # Center within each graph so pooled size/depth differences do not affect this diagnostic.
    reached = final >= 0
    index = np.flatnonzero(reached).astype(float)
    depth = np.argmax(d[:, reached] == final[reached], axis=0).astype(float)
    index -= index.mean()
    depth -= depth.mean()
    return np.array([index @ index, depth @ depth, index @ depth])


def label_values(ex):
    non_source = ex.distance[:, np.arange(len(ex.neighbors)) != ex.source]
    old, new = non_source[:-1], non_source[1:]
    finite = new >= 0
    # Monotonicity was checked above. A later return to an abandoned finite class is impossible.
    first_at_value = finite & (new != old)
    return dict(terminal_nodes=new[-1][finite[-1]],
                unique_nodes_ever=new[first_at_value],
                unique_nodes_before_terminal=new[:-1][first_at_value[:-1]],
                first_reached_nodes=new[finite & (old < 0)], node_rounds=new[finite])


def frequency_summary(counts):
    values = [counts.get(c, 0) for c in range(1, 119)]
    probs = (0, .01, .05, .25, .5, .75, .95, 1)
    quantiles = np.quantile(values, probs)
    return dict(minimum_classes=[i for i, x in enumerate(values, 1) if x == min(values)],
                zero_classes=[i for i, x in enumerate(values, 1) if not x],
                quantiles={f"p{round(100*p)}": float(q) for p, q in zip(probs, quantiles)})


def choose_k(maxima):
    outside = {split: value for split, value in maxima.items() if value >= 144}
    if not outside:
        return 144
    require(set(outside) == {"sparse"} and outside["sparse"] < 160,
            f"out-of-vocabulary distances outside permitted sparse fallback: {outside}")
    return 160


def audit_cache(cache, legacy=DEFAULT_CACHE):
    require(tuple(f.name for f in fields(GraphInputs)) == INPUT_FIELDS, "graph input schema changed")
    splits = {}
    all_hist = {key: Counter() for key in HISTOGRAMS}
    for split, count in COUNTS.items():
        dataset = CachedGraphs(cache, split, wide=True)
        require(len(dataset) == count, f"unexpected {split} graph count")
        original = (CachedGraphs(legacy, split, wide=False)
                    if (Path(legacy) / (split + ".npz")).is_file() else None)
        cov = np.zeros(3)
        bases = Counter()
        spans, drawn = [], []
        totals = Counter()
        peak = terminal_peak = -1
        for i, ex in enumerate(dataset):
            ref = (original[i] if original is not None and i < len(original)
                   else make_example(split, ex.seed))
            try:
                verify_translation(ref, ex)
                require(ex.base == wide_base(split, ex.seed), "base differs from independent draw")
                cov += verify_trace(ex)
            except ValueError as err:
                raise ValueError(f"{split} seed {ex.seed}: {err}") from err
            bases[ex.base] += 1
            peak = max(peak, int(ex.distance.max()))
            final_max = int(ex.distance[-1].max())
            terminal_peak = max(terminal_peak, final_max)
            spans.append(final_max - ex.base)
            drawn.append(ex.base)
            for key, values in label_values(ex).items():
                totals[key] += int(values.size)
                if split == "train":
                    all_hist[key].update({j: int(k) for j, k in enumerate(np.bincount(values)) if k})
            totals["bellman_rounds"] += ex.depth
            totals["verified_node_rounds_including_source_and_unreached"] += ex.depth * len(ex.neighbors)
        splits[split] = dict(graphs=count, seed_first=dataset[0].seed, seed_last=dataset[-1].seed,
                             payload_sha256=dataset.meta["payload_sha256"], generator_sha256=dataset.meta["generator_sha256"],
                             base_histogram=dict(sorted(bases.items())), max_truth_all_rounds=peak,
                             max_terminal_truth=terminal_peak, denominators=dict(totals),
                             index_vs_shortest_hop_depth_corr=float(cov[2] / np.sqrt(cov[0] * cov[1])),
                             base_vs_terminal_span_corr=(float(np.corrcoef(drawn, spans)[0, 1])
                                                        if len(bases) > 1 else None))
    require(set(splits["train"]["base_histogram"]) == set(range(116)), "training bases lack a value in 0..115")
    reserved = set()
    for split, row in splits.items():
        seeds = set(range(row["seed_first"], row["seed_last"] + 1))
        require(row["seed_first"] > 14_199, "overlap with stage-0 seed block")
        if split != "shift":
            require(not seeds.intersection(reserved), "unpaired seed ranges overlap")
            reserved.update(seeds)
    pair = CachedGraphs(cache, "test_id", wide=True)
    shift = CachedGraphs(cache, "shift", wide=True)
    delta_hist = Counter()
    for ref, shifted in zip(pair, shift, strict=True):
        verify_translation(ref, shifted)
        delta_hist[shifted.base - ref.base] += 1
    summaries = {key: frequency_summary(values) for key, values in all_hist.items()}
    for key in ("terminal_nodes", "unique_nodes_ever", "node_rounds"):
        require(not summaries[key]["zero_classes"], f"missing 1..118 training class in {key}")
    peaks = {split: row["max_truth_all_rounds"] for split, row in splits.items()}
    k = choose_k(peaks)
    return dict(passed=True, cache_format=WIDE_FORMAT, base_rule=WIDE_BASE_RULE,
                K=k, max_truth_all_rounds=max(peaks.values()), graphs=sum(COUNTS.values()),
                sparse_fallback=(k != 144), verified_shift_pairs=len(pair), splits=splits,
                paired_shift_minus_test_base_counts=dict(sorted(delta_hist.items())),
                distinct_seed_graphs=len(reserved),
                graph_input_fields=INPUT_FIELDS,
                input_check="Source flag and base are the only node features. Neighbor indices route edges. "
                            "Layer IDs, absolute node indices as features, H, and oracle labels are excluded.",
                verified_per_graph=["same topology/weights/seed/source/H/parent bits as legacy",
                                    "source anchor and fixed initial state", "terminal heap Dijkstra",
                                    "pure and monotone Bellman at every round", "complete predecessor tie set",
                                    "H is first fixed round", "independent seed-only base rule"],
                class_count_definitions=dict(terminal_nodes="last state t=H, count each reachable non-source once",
                    unique_nodes_ever="each (graph,node,class) once over t=1..H",
                    unique_nodes_before_terminal="each (graph,node,class) once over t=1..H-1",
                    first_reached_nodes="each node once at first reach",
                    node_rounds="all reachable non-source occurrences at t=1..H, no slack or padding"),
                train_class_counts={str(c): {key: counts[c] for key, counts in all_hist.items()} for c in range(k)},
                train_frequency_summary_classes_1_to_118=summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=WIDE_CACHE)
    parser.add_argument("--legacy-cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    report = audit_cache(args.cache, args.legacy_cache)
    with output_file(args.out) as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"PASS: {report['graphs']} graphs, {report['verified_shift_pairs']} pairs; "
          f"max truth {report['max_truth_all_rounds']} < K={report['K']}; {args.out}", flush=True)


if __name__ == "__main__":
    main()
