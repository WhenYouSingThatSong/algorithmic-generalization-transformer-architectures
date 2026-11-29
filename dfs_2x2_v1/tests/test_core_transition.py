"""The DFS state-transition table (DFS_AUDIT.md section 5.2) holds on every CLRS transition."""
from typing import Dict, Set

import numpy as np
from core_helpers import EXPERIMENT_ROOT

from core.data import load_unverified
from dfs_fields import COLOR_BLACK, COLOR_GRAY, COLOR_WHITE, HINT_FIELDS, Phase

ALLOWED_CHANGES: Dict[int, Set[str]] = {
    Phase.ROOT_START: {'s', 'u', 'v', 's_last'},
    Phase.DISCOVER: {'d', 'color', 'time', 'u'},
    Phase.PUSH_CHILD: {'pi_h', 'color', 's_prev', 's_last', 'v', 'u'},
    Phase.FINISH: {'color', 'f', 'time', 'v', 's_prev', 's_last', 'u'},
}
GRAPHS: int = 64


def load_traces(n: int = 32):
    data = load_unverified(EXPERIMENT_ROOT / f'data/dfs_data/test_n{n}.npz')
    return {k: v[:GRAPHS].numpy().astype(np.int64) for k, v in data.items()}


def changed_fields(trace, g: int, t: int) -> Set[str]:
    return {k for k in HINT_FIELDS if not np.array_equal(trace[k][g, t], trace[k][g, t + 1])}


def check_event(trace, g: int, t: int, n: int) -> None:
    h = lambda k, step=t + 1: trace[k][g, step]
    phase = int(trace['phase'][g, t + 1])
    assert changed_fields(trace, g, t) <= ALLOWED_CHANGES[phase], (g, t, Phase(phase).name, changed_fields(trace, g, t))
    u, top = int(h('u')), int(h('s_last'))
    if phase == Phase.ROOT_START:
        assert h('s') == u == top == h('v') and h('color')[u] == COLOR_WHITE
    elif phase == Phase.DISCOVER:
        assert u == top and h('color')[u] == COLOR_GRAY and h('d')[u] == h('time') == h('time', t) + 1
    elif phase == Phase.PUSH_CHILD:
        assert h('pi_h')[top] == u and h('color')[top] == COLOR_GRAY and h('s_prev')[top] == u and h('v') == top
    else:
        assert u == top and h('color')[u] == COLOR_BLACK and h('f')[u] == h('time') == h('time', t) + 1 and h('v') == n - 1


def check_pop(trace, g: int, t: int) -> None:
    """After a non-root FINISH the next hint resets the finished node's s_prev and moves control to its parent."""
    finished = int(trace['u'][g, t])
    parent = int(trace['s_prev'][g, t][finished])
    if parent == finished:
        return
    assert trace['s_prev'][g, t + 1][finished] == finished
    assert trace['u'][g, t + 1] == parent


def test_transition_table_on_clrs_traces() -> None:
    trace = load_traces()
    hints = trace['pi_h'].shape[1]
    for g in range(GRAPHS):
        for t in range(hints - 1):
            check_event(trace, g, t, 32)
            if trace['phase'][g, t] == Phase.FINISH:
                check_pop(trace, g, t)


def test_successor_relation_and_terminal_state() -> None:
    trace = load_traces()
    allowed = {Phase.ROOT_START: {Phase.DISCOVER}, Phase.DISCOVER: {Phase.PUSH_CHILD, Phase.FINISH},
               Phase.PUSH_CHILD: {Phase.DISCOVER}, Phase.FINISH: {Phase.PUSH_CHILD, Phase.FINISH, Phase.ROOT_START}}
    node = np.arange(32)
    for g in range(GRAPHS):
        phases = trace['phase'][g]
        assert phases[0] == Phase.ROOT_START and phases[-1] == Phase.FINISH
        assert all(int(b) in allowed[int(a)] for a, b in zip(phases[:-1], phases[1:]))
        assert np.all(trace['color'][g, -1] == COLOR_BLACK) and np.array_equal(trace['s_prev'][g, -1], node)
        assert np.array_equal(trace['pi_h'][g, -1], trace['pi'][g]) and trace['lengths'][g] == 96
