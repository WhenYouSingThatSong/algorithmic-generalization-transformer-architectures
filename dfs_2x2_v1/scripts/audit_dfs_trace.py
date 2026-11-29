"""Read-only statistics of CLRS dfs traces for budget, OOD and supervision design.

Audit seeds (990032/990064/990128) are disjoint from planned train/val/test seeds.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'data'))
from clrs_dfs_extract import concatenate_chunks, stream_clrs_dfs  # noqa: E402
from dfs_fields import COLOR_BLACK, COLOR_GRAY, COLOR_WHITE, NODE_FIELDS, Phase  # noqa: E402

AUDIT_SEED_BASE: int = 990000
PERCENTILES: List[int] = [0, 5, 50, 95, 100]
PI_AUDIT_GRAPHS: int = 64


def summarize(values: np.ndarray) -> Dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    result: Dict[str, float] = {'mean': float(values.mean()), 'std': float(values.std())}
    result.update({f'p{p}': float(np.percentile(values, p)) for p in PERCENTILES})
    return result


def gather_nodes(field: np.ndarray, index: np.ndarray) -> np.ndarray:
    return np.take_along_axis(field, index[..., None].astype(np.int64), -1)[..., 0]


def compute_phases(arrays: Dict[str, np.ndarray]) -> np.ndarray:
    color_u: np.ndarray = gather_nodes(arrays['color'], arrays['u'])
    phases: np.ndarray = np.full(color_u.shape, int(Phase.DISCOVER))
    phases[color_u == COLOR_BLACK] = int(Phase.FINISH)
    phases[arrays['s_last'] != arrays['u']] = int(Phase.PUSH_CHILD)
    phases[color_u == COLOR_WHITE] = int(Phase.ROOT_START)
    return phases


def compute_depth_by_walk(pi: np.ndarray) -> np.ndarray:
    depth: np.ndarray = np.zeros(pi.shape[0], dtype=np.int64)
    for graph, parents in enumerate(pi.astype(np.int64)):
        node_depth: np.ndarray = np.zeros(len(parents), dtype=np.int64)
        current: np.ndarray = np.arange(len(parents))
        for _ in range(len(parents)):
            is_root: np.ndarray = parents[current] == current
            node_depth += ~is_root
            current = parents[current]
        depth[graph] = node_depth.max()
    return depth


def compute_change_rates(arrays: Dict[str, np.ndarray]) -> Dict[str, float]:
    rates: Dict[str, float] = {}
    for name in NODE_FIELDS:
        rates[name] = float(np.mean(arrays[name][:, 1:] != arrays[name][:, :-1]))
    for name in ('s', 'u', 'v', 's_last', 'time'):
        rates[name] = float(np.mean(arrays[name][:, 1:] != arrays[name][:, :-1]))
    return rates


def check_redundancy(arrays: Dict[str, np.ndarray], phases: np.ndarray) -> Dict[str, float]:
    """Fraction of hints where a field equals a formula of the other fields."""
    node_count: int = arrays['pi_h'].shape[-1]
    identity: np.ndarray = np.arange(node_count)
    is_top: np.ndarray = identity == arrays['s_last'][..., None]
    gray: np.ndarray = arrays['color'] == COLOR_GRAY
    s_prev_formula: np.ndarray = np.where(gray | is_top, arrays['pi_h'], identity)
    time_formula: np.ndarray = np.maximum(arrays['d'].max(-1), arrays['f'].max(-1))
    pending_push: np.ndarray = (phases == int(Phase.PUSH_CHILD))[..., None] & is_top
    color_formula: np.ndarray = np.where(arrays['f'] > 0, COLOR_BLACK,
                                         np.where((arrays['d'] > 0) | pending_push, COLOR_GRAY, COLOR_WHITE))
    u_formula: np.ndarray = np.where(phases == int(Phase.PUSH_CHILD),
                                     gather_nodes(arrays['pi_h'], arrays['s_last']), arrays['s_last'])
    return dict(
        s_prev_equals_pi_on_stack=float(np.mean(np.all(s_prev_formula == arrays['s_prev'], -1))),
        time_equals_max_tick=float(np.mean(time_formula == arrays['time'])),
        color_from_d_f_and_pending_push=float(np.mean(np.all(color_formula == arrays['color'], -1))),
        u_from_s_last_and_pi=float(np.mean(u_formula == arrays['u'])),
        v_is_last_node_on_finish=float(np.mean(arrays['v'][phases == int(Phase.FINISH)] == node_count - 1)),
        v_equals_u_on_discover=float(np.mean(arrays['v'][phases == int(Phase.DISCOVER)]
                                             == arrays['u'][phases == int(Phase.DISCOVER)])),
    )


def count_pi_only_conflicts(arrays: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Within a trace, identical pi followed by different next pi (pi-only state is not Markov)."""
    conflicts, keys = 0, 0
    for trace in arrays['pi_h']:
        successors: Dict[bytes, set] = {}
        for step in range(len(trace) - 1):
            successors.setdefault(trace[step].tobytes(), set()).add(trace[step + 1].tobytes())
        keys += len(successors)
        conflicts += sum(len(v) > 1 for v in successors.values())
    return dict(distinct_pi_states=keys, pi_states_with_multiple_successors=conflicts)


def audit_size(node_count: int, count: int) -> Dict[str, object]:
    arrays: Dict[str, np.ndarray] = concatenate_chunks(
        list(stream_clrs_dfs(node_count, count, AUDIT_SEED_BASE + node_count, chunk=256)))
    phases: np.ndarray = compute_phases(arrays)
    gray_count: np.ndarray = (arrays['color'] == COLOR_GRAY).sum(-1)
    roots: np.ndarray = (arrays['pi'] == np.arange(node_count)).sum(-1)
    return dict(
        n=node_count, graphs=count, seed=AUDIT_SEED_BASE + node_count,
        hint_length=summarize(arrays['lengths']), transitions=summarize(arrays['lengths'] - 1),
        roots=summarize(roots), max_stack_depth=summarize(gray_count.max(-1)),
        tree_depth=summarize(compute_depth_by_walk(arrays['pi'])),
        max_tick=int(arrays['time'].max()), edge_density=float(arrays['A'].mean()),
        self_loops_per_graph=float(np.trace(arrays['A'], axis1=1, axis2=2).mean()),
        phase_fraction={p.name: float(np.mean(phases == int(p))) for p in Phase},
        change_rate_per_transition=compute_change_rates(arrays),
        redundancy=check_redundancy(arrays, phases),
        pi_only_markov=count_pi_only_conflicts({'pi_h': arrays['pi_h'][:PI_AUDIT_GRAPHS]}),
    )


def main(arguments: argparse.Namespace) -> None:
    results: List[Dict[str, object]] = [audit_size(n, arguments.count) for n in arguments.sizes]
    output: Path = Path(arguments.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--sizes', type=int, nargs='+', default=[32, 64, 128])
    parser.add_argument('--count', type=int, default=1024)
    parser.add_argument('--out', default=str(Path(__file__).resolve().parents[1] / 'reports/dfs_trace_audit.json'))
    main(parser.parse_args())
