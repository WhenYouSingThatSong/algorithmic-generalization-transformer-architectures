"""Compact integer representation of the CLRS `dfs` hint state.

Field names and semantics follow clrs/_src/specs.py SPECS['dfs'] and
clrs/_src/algorithms/graphs.py dfs(). Scalars d/f/time are stored as integer
ticks because CLRS increments time by exactly 0.01 per discovery/finish event.
"""
from dataclasses import dataclass
from enum import IntEnum
from typing import Dict

import numpy as np

CLRS_TIME_TICK: float = 0.01
COLOR_WHITE: int = 0
COLOR_GRAY: int = 1
COLOR_BLACK: int = 2
NUM_COLORS: int = 3
HINTS_PER_NODE: int = 3

NODE_POINTER_FIELDS: tuple = ('pi_h', 's_prev')
NODE_CATEGORICAL_FIELDS: tuple = ('color',)
NODE_TICK_FIELDS: tuple = ('d', 'f')
MASK_ONE_FIELDS: tuple = ('s', 'u', 'v', 's_last')
GRAPH_TICK_FIELDS: tuple = ('time',)
NODE_FIELDS: tuple = NODE_POINTER_FIELDS + NODE_CATEGORICAL_FIELDS + NODE_TICK_FIELDS
HINT_FIELDS: tuple = NODE_FIELDS + MASK_ONE_FIELDS + GRAPH_TICK_FIELDS


class Phase(IntEnum):
    """Event that produced a CLRS hint (derived label, not a CLRS field)."""
    ROOT_START = 0
    DISCOVER = 1
    PUSH_CHILD = 2
    FINISH = 3


@dataclass(frozen=True)
class DfsState:
    """One CLRS dfs hint for a single graph. Arrays have shape [n]."""
    pi_h: np.ndarray
    color: np.ndarray
    d: np.ndarray
    f: np.ndarray
    s_prev: np.ndarray
    s: int
    u: int
    v: int
    s_last: int
    time: int

    def copy_with(self, **changes: object) -> 'DfsState':
        values: Dict[str, object] = {name: getattr(self, name) for name in HINT_FIELDS}
        values = {k: (np.copy(v) if isinstance(v, np.ndarray) else v) for k, v in values.items()}
        values.update(changes)
        return DfsState(**values)

    def equals(self, other: 'DfsState') -> bool:
        return all(np.array_equal(getattr(self, k), getattr(other, k)) for k in HINT_FIELDS)


def create_initial_state(node_count: int) -> DfsState:
    """CLRS hint 0: nothing visited, root candidate 0. Derivable from n alone."""
    identity: np.ndarray = np.arange(node_count)
    zeros: np.ndarray = np.zeros(node_count, dtype=np.int64)
    return DfsState(pi_h=identity.copy(), color=zeros.copy(), d=zeros.copy(), f=zeros.copy(),
                    s_prev=identity.copy(), s=0, u=0, v=0, s_last=0, time=0)


def to_ticks(values: np.ndarray) -> np.ndarray:
    return np.rint(np.asarray(values, dtype=np.float64) / CLRS_TIME_TICK).astype(np.int64)
