"""Batched semantic checks equal the verified numpy reference; alternative DFS orders stay legal."""
import numpy as np
import torch
from core_helpers import EXPERIMENT_ROOT

from core.data import load_unverified
from core.semantics import FINAL_CHECKS, all_true, check_final, check_intermediate
from dfs_fields import COLOR_BLACK, DfsState
from dfs_reference import run_ordered_dfs
from dfs_semantics import check_dfs_timestamps, check_state_invariants
from dfs_state import FieldState

GRAPHS: int = 48
NUMPY_PREDICATES: tuple = ('white_is_untouched', 'gray_is_unfinished', 'black_is_finished', 'stack_is_chain',
                           'stack_matches_gray_nodes', 'ticks_are_distinct', 'time_is_latest_tick', 'control_is_on_stack')


def load(n: int = 32):
    data = load_unverified(EXPERIMENT_ROOT / f'data/dfs_data/test_n{n}.npz')
    return {k: v[:GRAPHS].long() for k, v in data.items()}


def state_at(data, step: int) -> FieldState:
    values = {k: data[k][:, step] for k in ('pi_h', 's_prev', 'color', 'd', 'f', 's', 'u', 'v', 's_last', 'time')}
    return FieldState(**values)


def to_numpy_state(state: FieldState, g: int) -> DfsState:
    node = {k: getattr(state, k)[g].numpy() for k in ('pi_h', 'color', 'd', 'f', 's_prev')}
    return DfsState(**node, **{k: int(getattr(state, k)[g]) for k in ('s', 'u', 'v', 's_last', 'time')})


def corrupt(state: FieldState, generator: torch.Generator) -> FieldState:
    out = state.clone()
    graphs, n = out.pi_h.shape
    rows = torch.arange(graphs)
    node = torch.randint(n, (graphs,), generator=generator)
    field = torch.randint(6, (1,), generator=generator).item()
    if field == 0:
        out.color[rows, node] = torch.randint(3, (graphs,), generator=generator)
    elif field == 1:
        out.s_prev[rows, node] = torch.randint(n, (graphs,), generator=generator)
    elif field == 2:
        out.d[rows, node] = torch.randint(2 * n, (graphs,), generator=generator)
    elif field == 3:
        out.s_last = torch.randint(n, (graphs,), generator=generator)
    elif field == 4:
        out.u = torch.randint(n, (graphs,), generator=generator)
    else:
        out.time = torch.randint(2 * n, (graphs,), generator=generator)
    return out


def assert_intermediate_matches(state: FieldState, adjacency: torch.Tensor) -> int:
    batched = check_intermediate(state, adjacency)
    mismatches = 0
    for g in range(len(adjacency)):
        reference = check_state_invariants(to_numpy_state(state, g))
        for name in NUMPY_PREDICATES:
            mismatches += int(bool(batched[name][g]) != reference[name])
    return mismatches


def test_intermediate_predicates_match_numpy_on_clrs_and_corrupted_states() -> None:
    data = load()
    generator = torch.Generator().manual_seed(5)
    invalid_seen = 0
    for step in range(0, data['pi_h'].shape[1], 7):
        clean = state_at(data, step)
        assert all_true(check_intermediate(clean, data['A'].float())).all(), f'CLRS hint {step} flagged invalid'
        assert assert_intermediate_matches(clean, data['A'].float()) == 0
        dirty = corrupt(clean, generator)
        assert assert_intermediate_matches(dirty, data['A'].float()) == 0
        invalid_seen += int((~all_true(check_intermediate(dirty, data['A'].float()))).sum())
    assert invalid_seen > 0


def final_tensors(data):
    return data['pi_h'][:, -1], data['d'][:, -1], data['f'][:, -1], data['color'][:, -1], data['A'].float()


def assert_final_matches(pi, d, f, color, adjacency) -> torch.Tensor:
    batched = check_final(pi, d, f, color, adjacency)
    for g in range(len(pi)):
        reference = check_dfs_timestamps(adjacency[g].numpy(), pi[g].numpy(), d[g].numpy(), f[g].numpy())
        for name in FINAL_CHECKS[:-1]:
            assert bool(batched[name][g]) == getattr(reference, name), (g, name)
    return all_true(batched)


def test_final_check_matches_numpy_and_accepts_clrs_outputs() -> None:
    pi, d, f, color, adjacency = final_tensors(load())
    assert assert_final_matches(pi, d, f, color, adjacency).all()
    generator = torch.Generator().manual_seed(11)
    rows = torch.arange(len(pi))
    for _ in range(4):
        bad_f = f.clone()
        bad_f[rows, torch.randint(32, (len(pi),), generator=generator)] = torch.randint(1, 65, (len(pi),), generator=generator)
        bad_pi = pi.clone()
        bad_pi[rows, torch.randint(32, (len(pi),), generator=generator)] = torch.randint(32, (len(pi),), generator=generator)
        assert_final_matches(pi, d, bad_f, color, adjacency)
        assert_final_matches(bad_pi, d, f, color, adjacency)


def test_alternative_dfs_order_is_semantic_but_not_exact() -> None:
    data = load()
    rng = np.random.default_rng(3)
    accepted, differs = 0, 0
    for g in range(16):
        adjacency = data['A'][g].numpy()
        n = len(adjacency)
        roots = rng.permutation(n)
        neighbors = [rng.permutation(n) for _ in range(n)]
        result = run_ordered_dfs(adjacency, roots, neighbors)
        pi, d, f = result.pi, result.d, result.f
        checks = check_final(*(torch.as_tensor(np.asarray(x))[None] for x in (pi, d, f)),
                             torch.full((1, n), COLOR_BLACK), torch.as_tensor(adjacency)[None].float())
        accepted += int(all_true(checks)[0])
        differs += int(not np.array_equal(pi, data['pi'][g].numpy()))
    assert accepted == 16 and differs > 0
