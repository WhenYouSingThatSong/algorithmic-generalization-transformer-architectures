"""Reproducible 1A graph families, conditioned on measured synchronous depth."""

import random
from dataclasses import dataclass

from simulator import Graph, Trace, clean_trace, descriptors


@dataclass(frozen=True)
class Recipe:
    shortcut: float
    backward_extra: float
    forward_weights: tuple[int, ...]

    def __post_init__(self):
        if not all(0 <= p <= 1 for p in (self.shortcut, self.backward_extra)):
            raise ValueError("recipe probabilities must be in [0, 1]")
        if not self.forward_weights or any(type(w) is not int or not 1 <= w <= 4 for w in self.forward_weights):
            raise ValueError("adjacent forward weights must be integers in [1, 4]")


CANDIDATES = {
    "bands-a": Recipe(0.55, 0.15, (1, 2, 3)),
    "bands-b": Recipe(0.70, 0.25, (1, 1, 2, 2, 3, 3, 4)),
    "bands-c": Recipe(0.72, 0.36, (1, 2, 2, 3)),
}
SPLITS = ("id", "depth12", "depth16", "depth20", "width", "shift", "sparse")
EXTRA_WEIGHTS = {"shortcut": (4, 5), "lateral": (1, 2, 3, 4, 5), "back": (2, 3, 4, 5)}
TARGET_RECIPROCAL_EDGE_FRACTION = 0.20


@dataclass(frozen=True)
class Sample:
    graph: Graph
    layer: tuple[int, ...] | None
    trace: Trace
    descriptors: dict
    attempts: int


def _layered(rng, levels, width, base, recipe):
    bands = [[0]] + [list(range(1 + i * width, 1 + (i + 1) * width)) for i in range(levels)]
    n = 1 + levels * width
    edges = {}
    parents = [set() for _ in range(n)]
    reciprocal_pairs = 0

    def add(u, v, kind):
        nonlocal reciprocal_pairs
        reciprocal_pairs += (v, u) in edges
        parents[v].add(u)
        weights = recipe.forward_weights if kind == "forward" else EXTRA_WEIGHTS[kind]
        edges[u, v] = rng.choice(weights)

    def choose_parent(v, candidates, kind, *, allow_excess=False):
        available = [u for u in candidates if u != v and u not in parents[v]
                     and (allow_excess or reciprocal_pairs < pair_budget or (v, u) not in edges)]
        if available:
            add(rng.choice(available), v, kind)
            return True
        return False

    for level in range(1, levels + 1):
        previous, current = bands[level - 1], bands[level]
        for v in current:
            add(rng.choice(previous), v, "forward")
        if level == 1:
            # Width OOD doubles non-source nodes. Give the source the same
            # 3/4 incoming-edge law by routing the others through a layer peer.
            order = rng.sample(current, len(current))
            direct = width if width <= 4 else width // 2
            for v in order[:direct]:
                add(v, 0, "back")
            for v, u in zip(order[direct:], order[:direct]):
                add(v, u, "lateral")
            continue
        return_to = rng.sample(previous, len(previous))
        # Preserve a return path for every node while limiting mandatory 2-cycles.
        rotations = [return_to[offset:] + return_to[:offset] for offset in range(width)]
        return_to = min(rotations, key=lambda row: sum((u, v) in edges for v, u in zip(current, row)))
        for v, u in zip(current, return_to):
            add(v, u, "back")

    # Draw indegrees before choosing optional parents. Independent per-edge
    # sampling otherwise gives deep graphs more incoming skips per node simply
    # because they contain fewer boundary nodes.
    degrees = [len(parents[0])] + [rng.choice((3, 3, 4, 4, 4, 5, 5)) for _ in range(n - 1)]
    pair_budget = round(TARGET_RECIPROCAL_EDGE_FRACTION * sum(degrees) / 2)
    # Allocate the global reciprocal-edge allowance without preferring early layers.
    for level in rng.sample(range(1, levels + 1), levels):
        previous, current = bands[level - 1], bands[level]
        following = bands[level + 1] if level < levels else ()
        far = [u for band in bands[max(0, level - 3):level - 1] for u in band]
        for v in current:
            target_degree = degrees[v]
            if far and rng.random() < recipe.shortcut:
                choose_parent(v, far, "shortcut")
            if len(parents[v]) < target_degree and following and rng.random() < recipe.backward_extra:
                choose_parent(v, following, "back")
            while len(parents[v]) < target_degree:
                near = [(previous, "forward"), (current, "lateral")]
                if rng.random() < 0.35:
                    near.reverse()
                options = (*near, (following, "back"), (far, "shortcut"))
                for candidates, kind in options:
                    if choose_parent(v, candidates, kind):
                        break
                else:
                    # Preserve the degree law if every remaining legal edge closes a 2-cycle.
                    if not any(choose_parent(v, nodes, kind, allow_excess=True) for nodes, kind in options):
                        raise ValueError(f"unable to fill indegree {target_degree} at layer {level}")

    perm = list(range(n))
    rng.shuffle(perm)
    labels = [0] * n
    for level, band in enumerate(bands):
        for old in band:
            labels[perm[old]] = level
    # Sorting by the new indices also removes construction order as a side channel.
    directed = tuple(sorted((perm[u], perm[v], w) for (u, v), w in edges.items()))
    return Graph(n, perm[0], base, directed), tuple(labels)


def _sparse(rng, base):
    n = 1 + rng.choice((3, 4)) * rng.randint(5, 8)
    edges = []
    for v in range(n):
        others = [u for u in range(n) if u != v]
        for u in rng.sample(others, rng.choice((3, 4))):
            edges.append((u, v, rng.randint(1, 5)))
    return Graph(n, rng.randrange(n), base, tuple(sorted(edges)))


def sample_graph(split: str, seed: int, recipe: Recipe, *, max_attempts=500) -> Sample:
    if split not in SPLITS or max_attempts < 1:
        raise ValueError("unknown split or invalid attempt limit")
    family = "id" if split == "shift" else split
    rng = random.Random(f"plan014-v2/{family}/{seed}")
    base = 0 if family.startswith("depth") else rng.randint(0, 60)
    if family == "sparse":
        for attempt in range(1, max_attempts + 1):
            graph = _sparse(rng, base)
            trace = clean_trace(graph)
            if trace.H >= 4 and None not in trace.distances[-1]:
                return Sample(graph, None, trace, descriptors(graph, trace), attempt)
        raise RuntimeError(f"could not sample fully source-reachable sparse graph with H >= 4 for {seed=}")

    depth_ood = family.startswith("depth")
    target = int(family[5:]) if depth_ood else None
    width = rng.choice((3, 4)) * (2 if family == "width" else 1)
    for attempt in range(1, max_attempts + 1):
        if depth_ood:
            levels = rng.randint(target - 1, (3 * target) // 2)
        else:
            # ID specifies an interval, not equal frequencies at each H.
            # Keep 16–33 ID nodes; width OOD doubles non-source nodes.
            min_levels = 5 if width in (3, 6) else 4
            levels = rng.randint(min_levels, 8)
        graph, layer = _layered(rng, levels, width, base, recipe)
        trace = clean_trace(graph)
        if (depth_ood and trace.H != target) or (not depth_ood and not 5 <= trace.H <= 8):
            continue
        if split == "shift":
            graph = Graph(graph.n, graph.source, 100, graph.edges)
            trace = clean_trace(graph)
        return Sample(graph, layer, trace, descriptors(graph, trace), attempt)
    raise RuntimeError(f"could not sample {split=} with H={target}, {seed=}, {recipe=} in {max_attempts} attempts")
