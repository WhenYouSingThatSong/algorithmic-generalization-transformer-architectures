"""Shortest-path edge composition, all-one BFS baseline, and off-trajectory audit."""

import random
from collections import Counter, deque

from simulator import repair


def tight_edge_weights(graph, final):
    """Count each directed edge in the union of final optimal predecessor sets once."""
    counts = Counter({weight: 0 for weight in range(1, 6)})
    for u, v, weight in graph.edges:
        if final[u] is not None and final[u] + weight == final[v]:
            counts[weight] += 1
    return counts


def unit_edge_bfs(graph, final):
    """Return exact finite distance hits on all reachable non-source nodes."""
    estimates = [None] * graph.n
    estimates[graph.source] = graph.base
    pending = deque([graph.source])
    while pending:
        u = pending.popleft()
        for v, weight in graph.outgoing[u]:
            if weight == 1 and estimates[v] is None:
                estimates[v] = estimates[u] + 1
                pending.append(v)
    eligible = [v for v, d in enumerate(final) if v != graph.source and d is not None]
    return sum(estimates[v] == final[v] for v in eligible), len(eligible)


def repair_probe(sample, split, seed):
    """Inject at the final fixed point, then time exact recovery of the whole graph."""
    graph, trace = sample.graph, sample.trace
    final = trace.distances[-1]
    eligible = [v for v, d in enumerate(final)
                if v != graph.source and d is not None and d > graph.base + 1]
    if not eligible:
        return dict(rho_eligible_nodes=0, rho_node=None, rho_clean_value=None,
                    rho_injected_value=None, rho_oracle=None)

    # Pair ID with its same-topology shift. Translating all values also
    # translates the corruption. This independent RNG never consumes generator draws.
    family = "id" if split == "shift" else split
    rng = random.Random(f"plan014-repair-v2/{family}/{seed}")
    node = rng.choice(eligible)
    value = rng.randint(graph.base + 1, final[node] - 1)
    damaged = list(final)
    damaged[node] = value
    rho = repair(graph, trace, trace.H, tuple(damaged), "bellman", budget=0).rho
    if rho is None:
        raise ValueError("a finite underestimate of a reachable node failed to recover")
    return dict(rho_eligible_nodes=len(eligible), rho_node=node, rho_clean_value=final[node],
                rho_injected_value=value, rho_oracle=rho)
