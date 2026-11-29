"""The independent transition function must reproduce CLRS dfs hints exactly."""
from typing import Dict, List

import numpy as np

from clrs_dfs_extract import concatenate_chunks, convert_feedback, read_state, stream_clrs_dfs
from dfs_fields import HINT_FIELDS, HINTS_PER_NODE, Phase, create_initial_state
from dfs_reference import infer_phase, run_reference_dfs, step_dfs_state

SIZES: List[int] = [2, 3, 5, 8, 16, 32, 64]
GRAPHS_PER_SIZE: int = 48


def sample_arrays(node_count: int, count: int, seed: int) -> Dict[str, np.ndarray]:
    return concatenate_chunks(list(stream_clrs_dfs(node_count, count, seed, chunk=count)))


def assert_reference_matches(arrays: Dict[str, np.ndarray], graph: int) -> None:
    actual_trace = run_reference_dfs(arrays['A'][graph])
    assert len(actual_trace.states) == int(arrays['lengths'][graph])
    for step, actual_state in enumerate(actual_trace.states):
        assert actual_state.equals(read_state(arrays, graph, step)), (graph, step)


def test_reference_trace_equals_clrs() -> None:
    for node_count in SIZES:
        arrays = sample_arrays(node_count, GRAPHS_PER_SIZE, seed=1000 + node_count)
        for graph in range(GRAPHS_PER_SIZE):
            assert_reference_matches(arrays, graph)


def test_every_clrs_hint_steps_to_next_hint() -> None:
    for node_count in SIZES:
        arrays = sample_arrays(node_count, 16, seed=2000 + node_count)
        for graph in range(16):
            steps = int(arrays['lengths'][graph])
            for step in range(steps - 1):
                actual_next = step_dfs_state(arrays['A'][graph], read_state(arrays, graph, step))
                assert actual_next.equals(read_state(arrays, graph, step + 1)), (graph, step)
            assert step_dfs_state(arrays['A'][graph], read_state(arrays, graph, steps - 1)) is None


def test_sparse_graphs_with_many_roots_match_clrs() -> None:
    import clrs
    for probability in (0.05, 0.1, 0.2):
        sampler, _ = clrs.build_sampler('dfs', num_samples=32, length=16, seed=7, p=(probability,))
        arrays = convert_feedback(sampler.next())
        assert np.mean(np.sum(arrays['pi'] == np.arange(16), -1)) > 1
        for graph in range(32):
            assert_reference_matches(arrays, graph)


def test_trace_length_is_three_n_and_output_is_last_hint() -> None:
    for node_count in SIZES:
        arrays = sample_arrays(node_count, 32, seed=3000 + node_count)
        assert np.all(arrays['lengths'] == HINTS_PER_NODE * node_count)
        assert np.array_equal(arrays['pi'], arrays['pi_h'][:, -1])
        assert np.all(arrays['time'][:, -1] == 2 * node_count)


def test_initial_hint_is_input_independent() -> None:
    arrays = sample_arrays(16, 32, seed=4000)
    expected_state = create_initial_state(16)
    for graph in range(32):
        assert read_state(arrays, graph, 0).equals(expected_state)


def test_phase_counts_per_graph() -> None:
    arrays = sample_arrays(16, 32, seed=5000)
    for graph in range(32):
        phases = [infer_phase(s) for s in run_reference_dfs(arrays['A'][graph]).states]
        roots = int(np.sum(arrays['pi'][graph] == np.arange(16)))
        assert np.bincount(phases, minlength=len(Phase)).tolist() == [roots, 16, 16 - roots, 16]


def test_streamed_chunks_equal_pregenerated_set() -> None:
    import clrs
    sampler, _ = clrs.build_sampler('dfs', num_samples=40, length=8, seed=77)
    expected = convert_feedback(sampler.next())
    actual = concatenate_chunks(list(stream_clrs_dfs(8, 40, 77, chunk=13)))
    for name in HINT_FIELDS + ('A', 'pi'):
        assert np.array_equal(actual[name], expected[name]), name
