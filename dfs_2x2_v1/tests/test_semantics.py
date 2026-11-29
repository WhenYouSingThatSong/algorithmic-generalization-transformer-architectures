"""Semantic validators accept every legal DFS order and reject corrupted results."""
import itertools

import numpy as np


from clrs_dfs_extract import concatenate_chunks, read_state, stream_clrs_dfs
from dfs_reference import run_ordered_dfs
from dfs_semantics import check_dfs_parents, check_dfs_timestamps, check_state_invariants

GRAPH_COUNT: int = 40


def random_graph(rng: np.random.RandomState, node_count: int, probability: float) -> np.ndarray:
    return rng.binomial(1, probability, (node_count, node_count))


def random_order_dfs(rng: np.random.RandomState, adjacency: np.ndarray):
    node_count = adjacency.shape[0]
    neighbor_orders = [rng.permutation(node_count) for _ in range(node_count)]
    return run_ordered_dfs(adjacency, rng.permutation(node_count), neighbor_orders)


def test_any_order_dfs_is_legal() -> None:
    rng = np.random.RandomState(11)
    for probability in (0.05, 0.15, 0.5, 0.9):
        for _ in range(GRAPH_COUNT):
            input_graph = random_graph(rng, 12, probability)
            actual = random_order_dfs(rng, input_graph)
            assert check_dfs_timestamps(input_graph, actual.pi, actual.d, actual.f).is_legal()
            assert check_dfs_parents(input_graph, actual.pi).is_legal()


def enumerate_legal_forests(adjacency: np.ndarray) -> set:
    node_count = adjacency.shape[0]
    per_node = [list(itertools.permutations(np.flatnonzero(adjacency[i]))) for i in range(node_count)]
    forests = set()
    for roots in itertools.permutations(range(node_count)):
        for orders in itertools.product(*per_node):
            forests.add(tuple(run_ordered_dfs(adjacency, roots, orders).pi.tolist()))
    return forests


def test_parent_check_equals_exhaustive_enumeration() -> None:
    rng = np.random.RandomState(13)
    node_count = 4
    all_parent_arrays = list(itertools.product(range(node_count), repeat=node_count))
    for probability in (0.25, 0.5, 0.75):
        for _ in range(6):
            input_graph = random_graph(rng, node_count, probability)
            expected = enumerate_legal_forests(input_graph)
            actual = {p for p in all_parent_arrays
                      if check_dfs_parents(input_graph, np.array(p)).is_legal()}
            assert actual == expected, (input_graph, actual ^ expected)


def test_clrs_final_state_is_legal() -> None:
    arrays = concatenate_chunks(list(stream_clrs_dfs(32, 64, 6000, chunk=64)))
    for graph in range(64):
        last = read_state(arrays, graph, -1)
        assert check_dfs_timestamps(arrays['A'][graph], arrays['pi'][graph], last.d, last.f).is_legal()
        assert check_dfs_parents(arrays['A'][graph], arrays['pi'][graph]).is_legal()


def test_every_clrs_hint_satisfies_invariants() -> None:
    arrays = concatenate_chunks(list(stream_clrs_dfs(10, 32, 6100, chunk=32)))
    for graph in range(32):
        for step in range(arrays['pi_h'].shape[1]):
            actual = check_state_invariants(read_state(arrays, graph, step))
            assert all(actual.values()), (graph, step, actual)


def test_parent_check_rejects_cycle_and_non_edge() -> None:
    input_graph = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    assert not check_dfs_parents(input_graph, np.array([2, 0, 1])).is_forest
    assert not check_dfs_parents(input_graph, np.array([0, 0, 0])).is_parent_tree_edge


def test_parent_check_rejects_conflicting_sibling_order() -> None:
    # Siblings 1 and 2 of root 0 reach each other: whichever is explored first
    # must absorb the other as a descendant.
    input_graph = np.array([[0, 1, 1], [0, 0, 1], [0, 1, 0]])
    assert not check_dfs_parents(input_graph, np.array([0, 0, 0])).is_legal()
    assert check_dfs_parents(input_graph, np.array([0, 0, 1])).is_legal()
    assert check_dfs_parents(input_graph, np.array([0, 2, 0])).is_legal()


def test_parent_check_root_order_rules() -> None:
    one_way = np.array([[0, 1], [0, 0]])
    two_way = np.array([[0, 1], [1, 0]])
    assert check_dfs_parents(one_way, np.array([0, 1])).is_legal()
    assert not check_dfs_parents(two_way, np.array([0, 1])).is_legal()


def test_timestamp_check_rejects_swapped_finish() -> None:
    rng = np.random.RandomState(12)
    rejected = 0
    for _ in range(GRAPH_COUNT):
        input_graph = random_graph(rng, 10, 0.3)
        actual = random_order_dfs(rng, input_graph)
        corrupted_f = actual.f.copy()
        first, second = rng.choice(10, 2, replace=False)
        corrupted_f[[first, second]] = corrupted_f[[second, first]]
        check = check_dfs_timestamps(input_graph, actual.pi, actual.d, corrupted_f)
        rejected += int(not check.is_legal())
    assert rejected >= GRAPH_COUNT * 0.9
