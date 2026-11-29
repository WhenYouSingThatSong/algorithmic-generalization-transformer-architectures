"""Order-free semantic checks for DFS outputs and intermediate CLRS hint states.

A DFS result is legal if SOME root order and neighbor order produce it, so the
CLRS index order is not required here (the exact metrics cover that). Self-loops
in CLRS `A` never affect DFS and are ignored.
"""
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np

from dfs_fields import COLOR_BLACK, COLOR_GRAY, COLOR_WHITE, DfsState


@dataclass(frozen=True)
class TimestampCheck:
    is_tick_permutation: bool
    is_discovery_before_finish: bool
    is_parenthesis_nested: bool
    is_parent_tree_edge: bool
    is_parent_immediate_enclosure: bool
    is_edge_condition_met: bool

    def is_legal(self) -> bool:
        return all(asdict(self).values())


@dataclass(frozen=True)
class ParentCheck:
    is_forest: bool
    is_parent_tree_edge: bool
    has_consistent_order: bool

    def is_legal(self) -> bool:
        return all(asdict(self).values())


def remove_self_loops(adjacency: np.ndarray) -> np.ndarray:
    return (adjacency != 0) & ~np.eye(adjacency.shape[0], dtype=bool)


def is_tick_permutation(d: np.ndarray, f: np.ndarray) -> bool:
    ticks: np.ndarray = np.concatenate([d, f])
    return bool(np.array_equal(np.sort(ticks), np.arange(1, 2 * len(d) + 1)))


def is_parenthesis_nested(d: np.ndarray, f: np.ndarray) -> bool:
    starts_inside: np.ndarray = (d[:, None] < d[None, :]) & (d[None, :] < f[:, None])
    ends_outside: np.ndarray = f[None, :] > f[:, None]
    return not bool(np.any(starts_inside & ends_outside))


def find_enclosing_parent(d: np.ndarray, f: np.ndarray, node: int) -> int:
    encloses: np.ndarray = (d < d[node]) & (f > f[node])
    if not encloses.any():
        return node
    candidates: np.ndarray = np.flatnonzero(encloses)
    return int(candidates[np.argmax(d[candidates])])


def are_parents_tree_edges(edges: np.ndarray, pi: np.ndarray) -> bool:
    non_roots: np.ndarray = np.flatnonzero(pi != np.arange(len(pi)))
    return bool(np.all(edges[pi[non_roots], non_roots]))


def check_dfs_timestamps(adjacency: np.ndarray, pi: np.ndarray, d: np.ndarray, f: np.ndarray) -> TimestampCheck:
    """d/f are integer ticks. Legal iff produced by DFS under some ordering."""
    edges: np.ndarray = remove_self_loops(adjacency)
    is_permutation: bool = is_tick_permutation(d, f)
    is_ordered: bool = bool(np.all(d < f))
    is_nested: bool = is_parenthesis_nested(d, f)
    enclosing: np.ndarray = np.array([find_enclosing_parent(d, f, i) for i in range(len(pi))])
    sources, targets = np.nonzero(edges)
    return TimestampCheck(
        is_tick_permutation=is_permutation, is_discovery_before_finish=is_ordered,
        is_parenthesis_nested=is_nested, is_parent_tree_edge=are_parents_tree_edges(edges, pi),
        is_parent_immediate_enclosure=bool(np.array_equal(enclosing, pi)),
        is_edge_condition_met=bool(np.all(d[targets] < f[sources])))


def compute_root_paths(pi: np.ndarray) -> Optional[List[List[int]]]:
    """Path [node, ..., root] for every node, or None if pi has a cycle."""
    paths: List[List[int]] = []
    for node in range(len(pi)):
        path: List[int] = [node]
        while pi[path[-1]] != path[-1]:
            if len(path) > len(pi):
                return None
            path.append(int(pi[path[-1]]))
        paths.append(path)
    return paths


def collect_order_constraints(edges: np.ndarray, paths: List[List[int]]) -> Dict[int, List[tuple]]:
    """Edge u->v outside u's ancestry/descendants forces v's branch before u's."""
    constraints: Dict[int, List[tuple]] = {}
    for source, target in zip(*np.nonzero(edges)):
        source_path, target_path = paths[source][::-1], paths[target][::-1]
        if target in source_path or source in target_path:
            continue
        depth: int = 0
        while depth < min(len(source_path), len(target_path)) and source_path[depth] == target_path[depth]:
            depth += 1
        branch_owner: int = source_path[depth - 1] if depth else -1
        constraints.setdefault(branch_owner, []).append((target_path[depth], source_path[depth]))
    return constraints


def is_acyclic(pairs: List[tuple]) -> bool:
    successors: Dict[int, set] = {}
    indegree: Dict[int, int] = {}
    for before, after in set(pairs):
        successors.setdefault(before, set()).add(after)
        indegree[after] = indegree.get(after, 0) + 1
        indegree.setdefault(before, 0)
    ready: List[int] = [k for k, v in indegree.items() if v == 0]
    visited: int = 0
    while ready:
        node: int = ready.pop()
        visited += 1
        for nxt in successors.get(node, ()):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                ready.append(nxt)
    return visited == len(indegree)


def check_dfs_parents(adjacency: np.ndarray, pi: np.ndarray) -> ParentCheck:
    """Is pi the DFS forest for some root order and neighbor order?"""
    edges: np.ndarray = remove_self_loops(adjacency)
    paths: Optional[List[List[int]]] = compute_root_paths(pi)
    if paths is None:
        return ParentCheck(is_forest=False, is_parent_tree_edge=are_parents_tree_edges(edges, pi),
                           has_consistent_order=False)
    constraints: Dict[int, List[tuple]] = collect_order_constraints(edges, paths)
    return ParentCheck(is_forest=True, is_parent_tree_edge=are_parents_tree_edges(edges, pi),
                       has_consistent_order=all(is_acyclic(v) for v in constraints.values()))


def read_stack(state: DfsState) -> Optional[List[int]]:
    stack: List[int] = [state.s_last]
    while state.s_prev[stack[-1]] != stack[-1]:
        if len(stack) > len(state.s_prev):
            return None
        stack.append(int(state.s_prev[stack[-1]]))
    return stack


def check_state_invariants(state: DfsState) -> Dict[str, bool]:
    """Necessary conditions for a CLRS dfs hint state to be reachable."""
    white, gray, black = (state.color == c for c in (COLOR_WHITE, COLOR_GRAY, COLOR_BLACK))
    identity: np.ndarray = np.arange(len(state.color))
    stack: Optional[List[int]] = read_stack(state)
    # The top may be white (root just selected) or black (finished, pop deferred).
    stack_below_top: set = set(stack or []) - ({state.s_last} if not gray[state.s_last] else set())
    ticks: np.ndarray = np.concatenate([state.d[state.d > 0], state.f[state.f > 0]])
    return dict(
        white_is_untouched=bool(np.all((state.d[white] == 0) & (state.f[white] == 0)
                                       & (state.pi_h[white] == identity[white])
                                       & (state.s_prev[white] == identity[white]))),
        gray_is_unfinished=bool(np.all(state.f[gray] == 0)),
        black_is_finished=bool(np.all((state.d[black] > 0) & (state.f[black] > state.d[black]))),
        stack_is_chain=stack is not None,
        stack_matches_gray_nodes=stack is not None and stack_below_top == set(np.flatnonzero(gray)),
        ticks_are_distinct=len(np.unique(ticks)) == len(ticks),
        time_is_latest_tick=state.time == (int(ticks.max()) if len(ticks) else 0),
        control_is_on_stack=state.u == state.s_last or state.u == int(state.s_prev[state.s_last]),
    )
