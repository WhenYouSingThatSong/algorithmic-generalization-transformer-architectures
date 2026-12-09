"""Exact synchronous shortest paths. None is unreachable; all finite values are integers."""

from dataclasses import dataclass, field
from heapq import heappop, heappush


State = tuple[int | None, ...]


@dataclass(frozen=True)
class Graph:
    n: int
    source: int
    base: int
    edges: tuple[tuple[int, int, int], ...]
    incoming: tuple = field(init=False, repr=False, compare=False)
    outgoing: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if type(self.n) is not int or self.n < 1:
            raise ValueError("n must be a positive integer")
        if type(self.source) is not int or not 0 <= self.source < self.n:
            raise ValueError("invalid source")
        if type(self.base) is not int or self.base < 0:
            raise ValueError("base must be a nonnegative integer")
        incoming, outgoing = [[] for _ in range(self.n)], [[] for _ in range(self.n)]
        seen = set()
        edges = tuple(tuple(edge) for edge in self.edges)
        for u, v, w in edges:
            if any(type(x) is not int for x in (u, v, w)):
                raise ValueError("edge endpoints and weights must be integers")
            if not (0 <= u < self.n and 0 <= v < self.n and w > 0) or (u, v) in seen:
                raise ValueError("invalid or duplicate directed edge")
            seen.add((u, v))
            outgoing[u].append((v, w))
            incoming[v].append((u, w))
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "incoming", tuple(tuple(row) for row in incoming))
        object.__setattr__(self, "outgoing", tuple(tuple(row) for row in outgoing))


def step(graph: Graph, state: State, operator: str) -> State:
    if operator not in ("monotone", "bellman"):
        raise ValueError("unknown relaxation operator")
    if len(state) != graph.n or state[graph.source] != graph.base:
        raise ValueError("expected a full state with an anchored source")
    if any(d is not None and type(d) is not int for d in state):
        raise ValueError("a finite distance must be an integer")
    updated = []
    for v, neighbors in enumerate(graph.incoming):
        best = state[v] if operator == "monotone" else None
        for u, weight in neighbors:
            if state[u] is not None:
                candidate = state[u] + weight
                if best is None or candidate < best:
                    best = candidate
        updated.append(graph.base if v == graph.source else best)
    return tuple(updated)


@dataclass(frozen=True)
class Trace:
    distances: tuple[State, ...]
    parents: tuple

    @property
    def H(self):
        return len(self.distances) - 1


def clean_trace(graph: Graph) -> Trace:
    initial = tuple(graph.base if v == graph.source else None for v in range(graph.n))
    states = [initial]
    parents = [((),) * graph.n]
    while True:
        old = states[-1]
        new = step(graph, old, "monotone")
        parents.append(tuple(
            tuple(u for u, w in row if old[u] is not None and old[u] + w == new[v])
            if v != graph.source and new[v] is not None else ()
            for v, row in enumerate(graph.incoming)
        ))
        states.append(new)
        if new == old:
            return Trace(tuple(states), tuple(parents))


def dijkstra(graph: Graph) -> State:
    """Independent terminal oracle using a priority queue and outgoing edges."""
    distances = [None] * graph.n
    distances[graph.source] = graph.base
    queue = [(graph.base, graph.source)]
    while queue:
        cost, u = heappop(queue)
        if distances[u] != cost:
            continue
        for v, w in graph.outgoing[u]:
            candidate = cost + w
            if distances[v] is None or candidate < distances[v]:
                distances[v] = candidate
                heappush(queue, (candidate, v))
    return tuple(distances)


def descriptors(graph: Graph, trace: Trace) -> dict:
    final = trace.distances[-1]
    reached = [v for v, value in enumerate(final) if v != graph.source and value is not None]
    revised = sum(next(row[v] for row in trace.distances if row[v] is not None) > final[v]
                  for v in reached)
    tied = sum(len(trace.parents[-1][v]) > 1 for v in reached)
    edges = {(u, v) for u, v, _ in graph.edges}
    reciprocal = sum((v, u) in edges for u, v in edges)
    return dict(n=graph.n, H=trace.H, reachable_non_source=len(reached),
                reachable_fraction=(len(reached) + 1) / graph.n, revised_nodes=revised,
                revision_rate=revised / len(reached) if reached else None,
                tied_nodes=tied, tie_fraction=tied / len(reached) if reached else None,
                edges=len(edges), mean_indegree=len(edges) / graph.n,
                max_indegree=max(map(len, graph.incoming)), reciprocal_edges=reciprocal,
                reciprocal_edge_fraction=reciprocal / len(edges) if edges else None,
                distance_span=max(d for d in final if d is not None) - graph.base)


def _persistent_ghost(graph, damaged, final):
    # A finite seed can keep an unreachable node finite indefinitely exactly
    # when it can enter a directed cycle outside the source-reachable region.
    ghost = {v for v, d in enumerate(damaged) if d is not None and final[v] is None}
    todo = list(ghost)
    while todo:
        u = todo.pop()
        for v, _ in graph.outgoing[u]:
            if final[v] is None and v not in ghost:
                ghost.add(v)
                todo.append(v)
    degree = {v: sum(u in ghost for u, _ in graph.incoming[v]) for v in ghost}
    todo = [v for v in ghost if degree[v] == 0]
    removed = 0
    while todo:
        u = todo.pop()
        removed += 1
        for v, _ in graph.outgoing[u]:
            if v in ghost:
                degree[v] -= 1
                if degree[v] == 0:
                    todo.append(v)
    return removed < len(ghost)


@dataclass(frozen=True)
class Repair:
    rho: int | None
    final_rho: int | None
    masks: tuple[tuple[bool, ...], ...]


def repair(graph: Graph, reference: Trace, start_step: int, damaged: State,
           operator: str, *, budget: int) -> Repair:
    """Compare to the clean state at t+j. Return exact hitting times and budget+1 masks."""
    if start_step < 0 or budget < 0:
        raise ValueError("start_step and budget must be nonnegative")
    state = tuple(damaged)
    step(graph, state, operator)  # validate the supplied boundary even for a zero budget
    final = reference.distances[-1]
    if operator == "monotone":
        impossible = any(d is not None and (target is None or d < target)
                         for d, target in zip(state, final))
    else:
        impossible = _persistent_ghost(graph, state, final)
    # With positive weights, all other finite-seed walks on reachable nodes
    # eventually cost more than an anchored shortest path. Ghost DAGs die out.
    masks = []
    rho = final_rho = None
    j = 0
    while True:
        expected = reference.distances[min(start_step + j, reference.H)]
        if j <= budget:
            masks.append(tuple(d == target for d, target in zip(state, expected)))
        if rho is None and state == expected:
            rho = j
        if final_rho is None and state == final:
            final_rho = j
        if j >= budget and (impossible or (rho is not None and final_rho is not None)):
            return Repair(rho, final_rho, tuple(masks))
        state = step(graph, state, operator)
        j += 1
