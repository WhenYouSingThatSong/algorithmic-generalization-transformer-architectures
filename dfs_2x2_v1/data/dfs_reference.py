"""Independent reimplementation of CLRS dfs as a one-hint transition function.

`step_dfs_state` maps hint t to hint t+1 using ONLY the hint fields and the
adjacency matrix. Reproducing every CLRS trace with it shows that the CLRS hint
state is Markov-complete, so it can serve as the recurrent algorithm state.
`run_ordered_dfs` is a separate textbook DFS with arbitrary root/neighbor order,
used to test that semantic validators accept every legal DFS, not only CLRS order.
"""
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from dfs_fields import (COLOR_BLACK, COLOR_GRAY, COLOR_WHITE, DfsState, Phase,
                        create_initial_state)


@dataclass(frozen=True)
class ReferenceTrace:
    states: List[DfsState]
    phases: List[Phase]


@dataclass(frozen=True)
class OrderedDfsResult:
    pi: np.ndarray
    d: np.ndarray
    f: np.ndarray


def infer_phase(state: DfsState) -> Phase:
    """Which CLRS event produced this hint; decidable from the hint alone."""
    if state.color[state.u] == COLOR_WHITE:
        return Phase.ROOT_START
    if state.s_last != state.u:
        return Phase.PUSH_CHILD
    if state.color[state.u] == COLOR_BLACK:
        return Phase.FINISH
    return Phase.DISCOVER


def find_white_neighbor(adjacency: np.ndarray, state: DfsState, node: int) -> Optional[int]:
    candidates: np.ndarray = np.flatnonzero((adjacency[node] != 0) & (state.color == COLOR_WHITE))
    return int(candidates[0]) if candidates.size else None


def discover(state: DfsState, node: int) -> DfsState:
    tick: int = state.time + 1
    d: np.ndarray = state.d.copy()
    color: np.ndarray = state.color.copy()
    d[node] = tick
    color[node] = COLOR_GRAY
    return state.copy_with(d=d, color=color, u=node, time=tick)


def push_child(state: DfsState, parent: int, child: int) -> DfsState:
    pi_h, color, s_prev = state.pi_h.copy(), state.color.copy(), state.s_prev.copy()
    pi_h[child] = parent
    color[child] = COLOR_GRAY
    s_prev[child] = state.s_last
    return state.copy_with(pi_h=pi_h, color=color, s_prev=s_prev, u=parent, v=child, s_last=child)


def finish(state: DfsState, node: int) -> DfsState:
    tick: int = state.time + 1
    color, f = state.color.copy(), state.f.copy()
    color[node] = COLOR_BLACK
    f[node] = tick
    # CLRS leaves the inner `for v in range(n)` exhausted, so v == n-1 here.
    return state.copy_with(color=color, f=f, u=node, v=len(color) - 1, time=tick)


def scan(adjacency: np.ndarray, state: DfsState, node: int) -> DfsState:
    child: Optional[int] = find_white_neighbor(adjacency, state, node)
    if child is not None:
        return push_child(state, node, child)
    return finish(state, node)


def pop_stack(state: DfsState) -> DfsState:
    s_prev: np.ndarray = state.s_prev.copy()
    below: int = int(s_prev[state.s_last])
    s_prev[state.s_last] = state.s_last
    return state.copy_with(s_prev=s_prev, s_last=below, u=below)


def start_next_root(state: DfsState) -> Optional[DfsState]:
    later_white: np.ndarray = np.flatnonzero(state.color[state.s + 1:] == COLOR_WHITE)
    if not later_white.size:
        return None
    root: int = state.s + 1 + int(later_white[0])
    return state.copy_with(s=root, u=root, v=root, s_last=root)


def step_after_finish(adjacency: np.ndarray, state: DfsState) -> Optional[DfsState]:
    if state.s_prev[state.u] == state.u:
        return start_next_root(state)
    popped: DfsState = pop_stack(state)
    return scan(adjacency, popped, popped.u)


def step_dfs_state(adjacency: np.ndarray, state: DfsState) -> Optional[DfsState]:
    """Next CLRS hint, or None when the hint is terminal."""
    phase: Phase = infer_phase(state)
    if phase == Phase.ROOT_START:
        return discover(state, state.u)
    if phase == Phase.PUSH_CHILD:
        return discover(state, state.s_last)
    if phase == Phase.DISCOVER:
        return scan(adjacency, state, state.u)
    return step_after_finish(adjacency, state)


def run_reference_dfs(adjacency: np.ndarray) -> ReferenceTrace:
    state: Optional[DfsState] = create_initial_state(adjacency.shape[0])
    states: List[DfsState] = []
    while state is not None:
        states.append(state)
        state = step_dfs_state(adjacency, state)
    return ReferenceTrace(states=states, phases=[infer_phase(s) for s in states])


def run_ordered_dfs(adjacency: np.ndarray, root_order: Sequence[int],
                    neighbor_orders: Sequence[Sequence[int]]) -> OrderedDfsResult:
    """Textbook DFS (CLRS 3rd ed. 22.3) with caller-defined orders; ticks 1..2n."""
    node_count: int = adjacency.shape[0]
    pi, d, f = np.arange(node_count), np.zeros(node_count, np.int64), np.zeros(node_count, np.int64)
    clock: List[int] = [0]

    def visit(node: int) -> None:
        clock[0] += 1
        d[node] = clock[0]
        for neighbor in neighbor_orders[node]:
            if adjacency[node, neighbor] and d[neighbor] == 0:
                pi[neighbor] = node
                visit(neighbor)
        clock[0] += 1
        f[node] = clock[0]

    for root in root_order:
        if d[root] == 0:
            visit(root)
    return OrderedDfsResult(pi=pi, d=d, f=f)
