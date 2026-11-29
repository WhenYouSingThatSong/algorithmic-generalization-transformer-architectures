"""Formal test and recovery evaluation for one checkpoint. Writes only under the analysis output directory."""
import argparse
import json
import sys
import time
from pathlib import Path
EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(EXPERIMENT_ROOT), str(EXPERIMENT_ROOT.parent)]
import numpy as np
import torch
from core.data import load_fixed, sequential_batches
from core.evaluation import evaluate_trajectories
from core.recovery import advance, injection
from core.semantics import distances
from models.corruption import corrupt_state
from models.looped_bfs import decode
from scripts.common import load_run

LOOPS: int = 12
DEGREE_EDGES: tuple[int, ...] = (0, 1, 5, 9, 17, 33, 65, 10**9)
DISTANCE_LABELS: tuple[str, ...] = ('unreachable', '0', '1', '2', '3', '4', '5plus')


def degree_bin(degree: np.ndarray) -> np.ndarray:
    return np.digitize(degree, DEGREE_EDGES[1:-1], right=False)


def distance_bin(dist: np.ndarray) -> np.ndarray:
    labels = np.full(dist.shape, 6, dtype=np.int64)
    labels[dist < 0] = 0
    for value in range(0, 5):
        labels[dist == value] = value + 1
    return labels


def diagnose(parent: np.ndarray, reach: np.ndarray, adj: np.ndarray, dist: np.ndarray,
             canonical: np.ndarray, truth: np.ndarray) -> dict[str, int]:
    graphs, nodes = parent.shape
    graph_index = np.arange(graphs)[:, None]
    node_index = np.arange(nodes)[None, :]
    bounds = (parent >= 0) & (parent < nodes)
    safe = np.clip(parent, 0, nodes - 1)
    edge = adj[graph_index, safe, node_index]
    parent_distance = dist[graph_index, safe]
    distance_ok = (parent_distance >= 0) & (parent_distance + 1 == dist)
    local = bounds & edge & distance_ok
    reachable = dist > 0
    source = dist == 0
    unreachable = dist < 0
    valid = np.where(reachable, local, bounds & (parent == node_index))
    semantic_reach = reach == (dist >= 0)
    exact_parent = parent == canonical
    exact_reach = reach == truth
    cursor = safe.copy()
    hit_source = dist[graph_index, cursor] == 0
    for _ in range(nodes):
        cursor = np.clip(parent[graph_index, cursor], 0, nodes - 1)
        hit_source |= dist[graph_index, cursor] == 0
    chain = valid & np.where(reachable, hit_source, True)
    position = np.broadcast_to(node_index, parent.shape).copy()
    reached_source = source.copy()
    on_cycle = np.zeros(parent.shape, dtype=bool)
    for _ in range(nodes):
        position = np.clip(parent[graph_index, position], 0, nodes - 1)
        reached_source |= dist[graph_index, position] == 0
        on_cycle |= (position == node_index) & ~reached_source
    joint = valid & semantic_reach
    return dict(
        nodes=int(parent.size), graphs=int(graphs),
        exact_parent=int(exact_parent.sum()), exact_reach=int(exact_reach.sum()),
        exact_joint_node=int((exact_parent & exact_reach).sum()), exact_fs=int((exact_parent & exact_reach).all(1).sum()),
        semantic_parent_all=int(valid.sum()),
        reachable_non_source_parent=int(valid[reachable].sum()), reachable_non_source_count=int(reachable.sum()),
        source_convention=int(valid[source].sum()), source_count=int(source.sum()),
        unreachable_convention=int(valid[unreachable].sum()), unreachable_count=int(unreachable.sum()),
        semantic_reach=int(semantic_reach.sum()), semantic_joint_node=int(joint.sum()),
        semantic_fs=int(joint.all(1).sum()), chain_joint_node=int((chain & semantic_reach).sum()),
        chain_fs=int((chain & semantic_reach).all(1).sum()),
        legal_alternative=int((~exact_parent & valid & reachable).sum()), invalid_parent=int((~valid).sum()),
        out_of_bounds=int((~bounds).sum()), missing_edge=int((reachable & bounds & ~edge).sum()),
        distance_wrong=int((reachable & bounds & edge & ~distance_ok).sum()),
        reach_errors=int((~exact_reach).sum()), semantic_reach_errors=int((~semantic_reach).sum()),
        source_pointer_errors=int((source & ~valid).sum()), unreachable_pointer_errors=int((unreachable & ~valid).sum()),
        cycle_nodes=int(on_cycle.sum()), cycle_graphs=int(on_cycle.any(1).sum()),
        chain_miss_nodes=int((reachable & ~hit_source).sum()), chain_miss_graphs=int((reachable & ~hit_source).any(1).sum()),
        exact_graph=int((exact_parent & exact_reach).all(1).sum()))


def strata(parent: np.ndarray, reach: np.ndarray, adj: np.ndarray, dist: np.ndarray, canonical: np.ndarray) -> dict:
    degree = adj.sum(-1)
    bins = degree_bin(degree)
    dbins = distance_bin(dist)
    graphs, nodes = parent.shape
    graph_index = np.arange(graphs)[:, None]
    safe = np.clip(parent, 0, nodes - 1)
    edge = adj[graph_index, safe, np.arange(nodes)[None, :]]
    parent_distance = dist[graph_index, safe]
    local = (parent >= 0) & (parent < nodes) & edge & (parent_distance >= 0) & (parent_distance + 1 == dist)
    valid = np.where(dist > 0, local, (parent >= 0) & (parent < nodes) & (parent == np.arange(nodes)[None, :]))
    exact = parent == canonical
    joint = valid & (reach == (dist >= 0))
    rows = []
    for kind, assignment, names in (
            ('out_degree', bins, [f'{DEGREE_EDGES[i]}-{DEGREE_EDGES[i+1]-1}' for i in range(len(DEGREE_EDGES)-1)]),
            ('bfs_distance', dbins, DISTANCE_LABELS)):
        for index, name in enumerate(names):
            mask = assignment == index
            count = int(mask.sum())
            rows.append(dict(kind=kind, bin=name, nodes=count,
                             exact_parent=int(exact[mask].sum()) if count else None,
                             semantic_parent=int(valid[mask].sum()) if count else None,
                             semantic_joint=int(joint[mask].sum()) if count else None))
    return rows


def self_test() -> None:
    adjacency = np.zeros((1, 5, 5), dtype=bool)
    adjacency[0, 0, [1, 2]] = True
    adjacency[0, 1, 3] = True
    adjacency[0, 2, 3] = True
    source = np.array([[1, 0, 0, 0, 0]])
    dist = distances(torch.tensor(adjacency), torch.tensor(source)).numpy()
    if dist.tolist() != [[0, 1, 1, 2, -1]]:
        raise AssertionError(dist.tolist())
    parent = np.array([[0, 0, 0, 2, 4]])
    reach = dist >= 0
    row = diagnose(parent, reach, adjacency, dist, parent, reach)
    if row['semantic_fs'] != 1 or row['invalid_parent'] != 0 or row['legal_alternative'] != 0:
        raise AssertionError(row)


def trajectory_task(model, config: dict, device: torch.device, out: Path) -> None:
    for n in (32, 64, 128):
        destination = out / f'n{n}_loops.json'
        if destination.exists():
            continue
        data = load_fixed(config['data']['test'][n])
        batches = sequential_batches(data, device, 32 if n < 128 else 16)
        started = time.time()
        curve, arrays = evaluate_trajectories(model, batches, LOOPS, keep_arrays=True)
        parent = arrays['parent'].astype(np.int16)
        reach = arrays['reach'].astype(bool)
        adjacency = (data['adj'].numpy() > 0.5)
        dist = distances(data['adj'], data['s']).numpy()
        canonical = data['out'].numpy()
        truth = data['final_reach'].numpy() > 0.5
        if not np.array_equal(truth, dist >= 0):
            raise RuntimeError(f'n={n} final_reach disagrees with independent BFS reachability')
        loops = []
        exact_fs = np.zeros((LOOPS + 1, parent.shape[1]), dtype=np.uint8)
        semantic_fs = np.zeros_like(exact_fs)
        previous_parent = None
        previous_reach = None
        previous_joint = None
        for loop in range(LOOPS + 1):
            row = diagnose(parent[loop], reach[loop], adjacency, dist, canonical, truth)
            graphs, nodes = parent[loop].shape
            graph_index = np.arange(graphs)[:, None]
            node_index = np.arange(nodes)[None, :]
            safe = np.clip(parent[loop], 0, nodes - 1)
            edge = adjacency[graph_index, safe, node_index]
            parent_distance = dist[graph_index, safe]
            local = edge & (parent_distance >= 0) & (parent_distance + 1 == dist)
            valid = np.where(dist > 0, local, parent[loop] == node_index)
            joint = valid & (reach[loop] == (dist >= 0))
            exact_fs[loop] = ((parent[loop] == canonical) & (reach[loop] == truth)).all(1)
            semantic_fs[loop] = joint.all(1)
            if previous_parent is not None:
                row['parent_changed_nodes'] = int((parent[loop] != previous_parent).sum())
                row['reach_changed_nodes'] = int((reach[loop] != previous_reach).sum())
                stayed = int((previous_joint & joint).sum())
                lost = int((previous_joint & ~joint).sum())
                gained = int((~previous_joint & joint).sum())
                row.update(joint_retained_nodes=stayed, joint_regressed_nodes=lost, joint_recovered_nodes=gained,
                           joint_previous_valid=int(previous_joint.sum()))
            previous_parent, previous_reach, previous_joint = parent[loop], reach[loop], joint
            loops.append(dict(loop=loop, **row))
        payload = dict(n=n, loops=LOOPS, graphs=int(parent.shape[1]), seconds=time.time() - started,
                       production_curve=curve, diagnosis=loops,
                       strata_loop4=strata(parent[4], reach[4], adjacency, dist, canonical),
                       strata_loop12=strata(parent[12], reach[12], adjacency, dist, canonical))
        np.savez_compressed(out / f'n{n}_graphs.npz', exact_fs=exact_fs, semantic_fs=semantic_fs,
                            parent4=parent[4], reach4=reach[4], parent12=parent[12], reach12=reach[12])
        destination.write_text(json.dumps(payload))
        print(f'trajectory n={n} semantic_fs4={loops[4]["semantic_fs"]} exact_fs4={loops[4]["exact_fs"]} seconds={payload["seconds"]:.1f}', flush=True)


def first_times(valid_by_loop: np.ndarray) -> np.ndarray:
    """Loop 0 is the injected state. A hit there is not a recovery."""
    recovered = valid_by_loop[1:]
    any_hit = recovered.any(0)
    return np.where(any_hit, recovered.argmax(0) + 1, -1)


@torch.no_grad()
def recovery_task(model, config: dict, device: torch.device, out: Path) -> None:
    from collections import defaultdict
    from core.semantics import node_validity
    plan_root = EXPERIMENT_ROOT / 'data'
    manifest = json.loads((plan_root / 'recovery_plan_manifest.json').read_text())
    for n in (32, 64, 128):
        destination = out / f'recovery_n{n}.json'
        if destination.exists():
            continue
        spec = manifest[str(n)]
        plan = torch.load(plan_root / spec['path'], weights_only=False)
        batches = sequential_batches(load_fixed(config['data']['test'][n]), device, 16)
        post = int(plan['post_loops'])
        blank = lambda: [defaultdict(int) for _ in range(post + 1)]
        totals: dict[tuple, list] = defaultdict(blank)
        started = time.time()
        offset = 0
        for batch in batches:
            target = plan['target'][offset:offset + len(batch['s'])].to(batch['s'].device)
            offset += len(batch['s'])
            dist = distances(batch['adj'], batch['s'])
            natural = advance(model, batch, model.initial(batch), plan['injection_loop'])[-1]
            truth_reach = batch['final_reach'] > 0.5
            for start in ('natural', 'teacher'):
                if start == 'teacher':
                    base = (torch.nn.functional.one_hot(batch['out'], batch['s'].shape[-1]).float(), batch['final_reach'].clone(), natural[2])
                else:
                    base = natural
                base_parent, base_reach = decode(base)
                base_valid = node_validity(base_parent, base_reach, batch['adj'], dist)
                for static_off in (False, True):
                    for condition in ('parent', 'reach', 'both'):
                        mask, pointer_target, reach_target = injection(batch, base, target, condition)
                        for operation in ('swap', 'onehot'):
                            corrupted = corrupt_state(base, mask, pointer_target, reach_target, operation)
                            dirty_states = advance(model, batch, corrupted, post, static_off=static_off)
                            key = (start, condition, operation, static_off)
                            injected_parent, injected_reach = decode(corrupted)
                            injected_valid = node_validity(injected_parent, injected_reach, batch['adj'], dist)
                            eligible = (base_valid & ~injected_valid & mask).any(-1)
                            others = ~mask & base_valid
                            children = (batch['out'] == target[:, None]) & ~mask & (dist > 0)
                            valid_target = []
                            for state_index, state in enumerate(dirty_states):
                                parent, reach = decode(state)
                                valid = node_validity(parent, reach, batch['adj'], dist)
                                valid_target.append(valid.gather(1, target[:, None]).squeeze(1))
                                counts = totals[key][state_index]
                                counts['graphs'] += len(target)
                                counts['eligible'] += int(eligible.sum())
                                counts['target_recovered'] += int((valid_target[-1] & eligible).sum())
                                counts['other_base'] += int(others.sum())
                                counts['other_retained'] += int((others & valid).sum())
                                counts['children_base'] += int((children & base_valid).sum())
                                counts['children_broken'] += int((children & base_valid & ~valid).sum())
                                counts['semantic_fs'] += int(valid.all(-1).sum())
                                counts['exact_fs'] += int(((parent == batch['out']) & (reach == truth_reach)).all(-1).sum())
                                counts['semantic_fs_eligible'] += int((valid.all(-1) & eligible).sum())
                                counts['exact_fs_eligible'] += int((((parent == batch['out']) & (reach == truth_reach)).all(-1) & eligible).sum())
                            stacked = torch.stack(valid_target).cpu().numpy()
                            first = first_times(stacked)
                            eligible_np = eligible.cpu().numpy()
                            counts = totals[key][0]
                            counts['parent_self'] += int(((injected_parent == torch.arange(batch['s'].shape[-1], device=batch['s'].device)) & mask).any(-1).sum()) if condition != 'reach' else 0
                            counts['reach_zero'] += int(((injected_reach == 0) & mask).any(-1).sum()) if condition != 'parent' else 0
                            counts['parent_changed'] += int((injected_parent.gather(1, target[:, None]).squeeze(1) != base_parent.gather(1, target[:, None]).squeeze(1)).sum())
                            counts['reach_changed'] += int(((injected_reach > 0.5).gather(1, target[:, None]).squeeze(1) != (base_reach > 0.5).gather(1, target[:, None]).squeeze(1)).sum())
                            for index, is_eligible in enumerate(eligible_np):
                                if not is_eligible:
                                    continue
                                if first[index] < 0:
                                    counts['censored'] += 1
                                    continue
                                counts[f'first_{int(first[index])}'] += 1
                                tail = stacked[first[index]:, index]
                                counts['sustained'] += int(bool(tail.all()))
                                counts['relapsed'] += int(bool((~tail).any()))
        rows = []
        for key, series in sorted(totals.items()):
            start, condition, operation, static_off = key
            curves = []
            for loop, counts in enumerate(series):
                eligible = counts['eligible']
                other = counts['other_base']
                curves.append(dict(post_loop=loop, **{name: int(value) for name, value in counts.items()},
                                   recovery_rate=(counts['target_recovered'] / eligible) if eligible else None,
                                   retention=(counts['other_retained'] / other) if other else None,
                                   regression=((other - counts['other_retained']) / other) if other else None,
                                   child_propagation=(counts['children_broken'] / counts['children_base']) if counts['children_base'] else None,
                                   semantic_fs_rate=counts['semantic_fs'] / counts['graphs'] if counts['graphs'] else None,
                                   exact_fs_rate=counts['exact_fs'] / counts['graphs'] if counts['graphs'] else None))
            rows.append(dict(start=start, condition=condition, operation=operation, static_off=static_off, curve=curves))
        destination.write_text(json.dumps(dict(n=n, plan_sha256=spec['sha256'], plan_seed=plan['seed'],
                                              injection_loop=int(plan['injection_loop']), post_loops=post,
                                              seconds=time.time() - started, results=rows)))
        print(f'recovery n={n} seconds={time.time()-started:.1f}', flush=True)


def main() -> None:
    self_test()
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--stages', nargs='+', default=['trajectory', 'recovery'])
    args = parser.parse_args()
    if args.device.startswith('cuda'):
        torch.cuda.set_per_process_memory_fraction(0.15)
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('medium')
    model, config = load_run(Path(args.run), device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if 'trajectory' in args.stages:
        trajectory_task(model, config, device, out)
    if 'recovery' in args.stages:
        recovery_task(model, config, device, out)
    (out / 'DONE').write_text('trajectory and recovery\n' if set(args.stages) == {'trajectory', 'recovery'} else ' '.join(args.stages) + '\n')


if __name__ == '__main__':
    main()
