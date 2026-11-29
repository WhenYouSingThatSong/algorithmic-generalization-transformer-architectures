"""Build the formal-test tables and figures from completed trajectory outputs."""
import csv
import json
from pathlib import Path
import numpy as np
EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]
RAW = EXPERIMENT_ROOT / 'reports' / 'formal_test_v1' / 'raw'
OUT = EXPERIMENT_ROOT / 'reports' / 'formal_test_v1'
FIGURES = OUT / 'figures'
CAPACITIES = ('2L256', '4L384')
GROUPS = ('A', 'B', 'C', 'D')
SEEDS = (42, 1234, 2025)
LATENT = {'A': 'discrete', 'B': 'discrete', 'C': 'continuous', 'D': 'continuous'}
CORRECTION = {'A': False, 'B': True, 'C': False, 'D': True}
RATE_FIELDS = (
    ('exact_parent_acc', 'exact_parent', 'nodes'),
    ('exact_reach_acc', 'exact_reach', 'nodes'),
    ('exact_joint_node_acc', 'exact_joint_node', 'nodes'),
    ('exact_fs', 'exact_fs', 'graphs'),
    ('semantic_parent_validity', 'semantic_parent_all', 'nodes'),
    ('reachable_non_source_parent_validity', 'reachable_non_source_parent', 'reachable_non_source_count'),
    ('source_convention_accuracy', 'source_convention', 'source_count'),
    ('unreachable_convention_accuracy', 'unreachable_convention', 'unreachable_count'),
    ('semantic_reach_acc', 'semantic_reach', 'nodes'),
    ('semantic_joint_node_acc', 'semantic_joint_node', 'nodes'),
    ('semantic_fs', 'semantic_fs', 'graphs'),
    ('chain_joint_node_acc', 'chain_joint_node', 'nodes'),
    ('chain_fs', 'chain_fs', 'graphs'),
)
MAIN_METRICS = ('exact_fs', 'semantic_fs', 'exact_parent_acc', 'reachable_non_source_parent_validity', 'semantic_joint_node_acc')


def divide(numerator: int, denominator: int):
    return None if not denominator else numerator / denominator


def sample_std(values: list[float]) -> float:
    if len(values) < 2:
        return float('nan')
    mean = sum(values) / len(values)
    return (sum((value - mean) ** 2 for value in values) / (len(values) - 1)) ** 0.5


def parse_name(name: str) -> tuple[str, str, int]:
    capacity, group, seed = name.split('_')
    return capacity, group, int(seed.removeprefix('seed'))


def load_runs() -> dict[str, dict[int, dict]]:
    runs = {}
    for directory in sorted(path for path in RAW.iterdir() if path.is_dir()):
        payload = {}
        for n in (32, 64, 128):
            path = directory / f'n{n}_loops.json'
            if not path.exists():
                raise FileNotFoundError(path)
            payload[n] = json.loads(path.read_text())
        runs[directory.name] = payload
    return runs


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f'no rows for {path}')
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rate_row(item: dict) -> dict:
    row = {}
    for name, numerator, denominator in RATE_FIELDS:
        row[name] = divide(item[numerator], item[denominator])
    previous = item.get('joint_previous_valid')
    row['joint_retention'] = divide(item.get('joint_retained_nodes', 0), previous) if previous else None
    row['joint_regression'] = divide(item.get('joint_regressed_nodes', 0), previous) if previous else None
    invalid_before = None if previous is None else item['nodes'] - previous
    row['joint_recovery'] = divide(item.get('joint_recovered_nodes', 0), invalid_before) if invalid_before else None
    row['parent_change_rate'] = divide(item['parent_changed_nodes'], item['nodes']) if 'parent_changed_nodes' in item else None
    row['reach_change_rate'] = divide(item['reach_changed_nodes'], item['nodes']) if 'reach_changed_nodes' in item else None
    return row


def main() -> None:
    runs = load_runs()
    expected = [f'{capacity}_{group}_seed{seed}' for capacity in CAPACITIES for group in GROUPS for seed in SEEDS]
    if sorted(runs) != sorted(expected):
        raise SystemExit(f'missing runs: {sorted(set(expected) - set(runs))}')
    FIGURES.mkdir(parents=True, exist_ok=True)
    test_rows, node_rows, error_rows, loop_rows, transition_rows, strata_rows = [], [], [], [], [], []
    for name in expected:
        capacity, group, seed = parse_name(name)
        for n, payload in runs[name].items():
            graphs = np.load(RAW / name / f'n{n}_graphs.npz')
            exact = graphs['exact_fs']
            semantic = graphs['semantic_fs']
            for item in payload['diagnosis']:
                rates = rate_row(item)
                base = dict(run=name, capacity=capacity, group=group, seed=seed, latent=LATENT[group],
                            self_correction=CORRECTION[group], n=n, loop=item['loop'], graphs=item['graphs'], nodes=item['nodes'])
                test_rows.append({**base, **rates})
                node_rows.append({**base, **{key: item[key] for key in (
                    'exact_parent', 'exact_reach', 'exact_joint_node', 'semantic_parent_all', 'semantic_joint_node',
                    'reachable_non_source_parent', 'reachable_non_source_count', 'legal_alternative', 'invalid_parent')}})
                error_rows.append({**base, **{key: item[key] for key in (
                    'legal_alternative', 'invalid_parent', 'out_of_bounds', 'missing_edge', 'distance_wrong', 'reach_errors',
                    'source_pointer_errors', 'unreachable_pointer_errors', 'cycle_nodes', 'cycle_graphs', 'chain_miss_nodes', 'chain_miss_graphs',
                    'exact_parent', 'semantic_fs', 'exact_fs')}})
                loop_rows.append({**base, **rates})
            improved_exact = int((~exact[4].astype(bool) & exact[12].astype(bool)).sum())
            worse_exact = int((exact[4].astype(bool) & ~exact[12].astype(bool)).sum())
            same_exact = int((exact[4] == exact[12]).sum())
            improved_semantic = int((~semantic[4].astype(bool) & semantic[12].astype(bool)).sum())
            worse_semantic = int((semantic[4].astype(bool) & ~semantic[12].astype(bool)).sum())
            same_semantic = int((semantic[4] == semantic[12]).sum())
            transition_rows.append(dict(run=name, capacity=capacity, group=group, seed=seed, n=n, graphs=int(exact.shape[1]),
                                        exact_improved=improved_exact, exact_same=same_exact, exact_worse=worse_exact,
                                        semantic_improved=improved_semantic, semantic_same=same_semantic, semantic_worse=worse_semantic,
                                        exact_fs_loop4=float(exact[4].mean()), exact_fs_loop12=float(exact[12].mean()),
                                        semantic_fs_loop4=float(semantic[4].mean()), semantic_fs_loop12=float(semantic[12].mean())))
            for label, rows in (('4', payload['strata_loop4']), ('12', payload['strata_loop12'])):
                for row in rows:
                    strata_rows.append(dict(run=name, capacity=capacity, group=group, seed=seed, n=n, loop=int(label), **row,
                                            exact_parent_acc=divide(row['exact_parent'], row['nodes']) if row['nodes'] else None,
                                            semantic_parent_acc=divide(row['semantic_parent'], row['nodes']) if row['nodes'] else None,
                                            semantic_joint_acc=divide(row['semantic_joint'], row['nodes']) if row['nodes'] else None))
    summary = [row for row in test_rows if row['loop'] in (4, 12)]
    paired, effects = factorial(runs)
    write_csv(OUT / 'TEST_RESULTS.csv', test_rows)
    write_csv(OUT / 'NODE_METRICS.csv', node_rows)
    write_csv(OUT / 'PARENT_ERROR_DIAGNOSIS.csv', error_rows)
    write_csv(OUT / 'LOOP_METRICS.csv', loop_rows)
    write_csv(OUT / 'LOOP_TRANSITIONS.csv', transition_rows)
    write_csv(OUT / 'DEGREE_STRATIFIED_RESULTS.csv', strata_rows)
    write_csv(OUT / 'PER_SEED_SUMMARY.csv', summary)
    write_csv(OUT / 'FACTORIAL_PAIRED_DIFFS.csv', paired)
    write_csv(OUT / 'FACTORIAL_EFFECTS.csv', effects)
    graph_metrics(runs)
    make_figures(summary, effects, test_rows, strata_rows)
    print(f'runs={len(runs)} test_rows={len(test_rows)} effects={len(effects)}', flush=True)


def graph_metrics(runs: dict) -> None:
    path = OUT / 'GRAPH_METRICS.csv'
    with path.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['run', 'n', 'graph_id', 'loop', 'exact_fs', 'semantic_fs'])
        for name, payload in runs.items():
            for n in payload:
                arrays = np.load(RAW / name / f'n{n}_graphs.npz')
                exact, semantic = arrays['exact_fs'], arrays['semantic_fs']
                for loop in (0, 4, 12):
                    for graph_id in range(exact.shape[1]):
                        writer.writerow([name, n, graph_id, loop, int(exact[loop, graph_id]), int(semantic[loop, graph_id])])


def lookup(runs: dict, capacity: str, group: str, seed: int, n: int, loop: int) -> dict:
    item = runs[f'{capacity}_{group}_seed{seed}'][n]['diagnosis'][loop]
    return rate_row(item)


def factorial(runs: dict) -> tuple[list[dict], list[dict]]:
    contrasts = (('B-A', 'B', 'A'), ('D-C', 'D', 'C'), ('C-A', 'C', 'A'), ('D-B', 'D', 'B'))
    paired, effects = [], []
    for capacity in CAPACITIES:
        for n in (32, 64, 128):
            for loop in (4, 12):
                for metric in MAIN_METRICS:
                    seed_values = {}
                    for label, left, right in contrasts:
                        diffs = []
                        for seed in SEEDS:
                            diff = lookup(runs, capacity, left, seed, n, loop)[metric] - lookup(runs, capacity, right, seed, n, loop)[metric]
                            diffs.append(diff)
                            paired.append(dict(capacity=capacity, n=n, loop=loop, contrast=label, metric=metric, seed=seed, difference=diff))
                        seed_values[label] = diffs
                        effects.append(dict(capacity=capacity, n=n, loop=loop, contrast=label, metric=metric,
                                            mean=sum(diffs) / len(diffs), sample_std=sample_std(diffs),
                                            seed42=diffs[0], seed1234=diffs[1], seed2025=diffs[2],
                                            uncertainty='three training seeds; sample std is not a confidence interval'))
                    interaction = [seed_values['D-C'][index] - seed_values['B-A'][index] for index in range(3)]
                    for index, seed in enumerate(SEEDS):
                        paired.append(dict(capacity=capacity, n=n, loop=loop, contrast='(D-C)-(B-A)', metric=metric, seed=seed, difference=interaction[index]))
                    effects.append(dict(capacity=capacity, n=n, loop=loop, contrast='(D-C)-(B-A)', metric=metric,
                                        mean=sum(interaction) / 3, sample_std=sample_std(interaction),
                                        seed42=interaction[0], seed1234=interaction[1], seed2025=interaction[2],
                                        uncertainty='three training seeds; sample std is not a confidence interval'))
    return paired, effects


def make_figures(summary: list[dict], effects: list[dict], curves: list[dict], strata: list[dict]) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for metric, title in (('exact_fs', 'Exact FS'), ('semantic_fs', 'Semantic FS')):
        figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
        for axis, capacity in zip(axes, CAPACITIES):
            for group_index, group in enumerate(GROUPS):
                for n_index, n in enumerate((32, 64, 128)):
                    values = [row[metric] for row in summary if row['capacity'] == capacity and row['group'] == group and row['n'] == n and row['loop'] == 4]
                    position = group_index + (n_index - 1) * 0.25
                    axis.errorbar(position, np.mean(values), yerr=sample_std(values), fmt='o', label=f'n={n}' if group_index == 0 else None)
            axis.set_xticks(range(4), GROUPS)
            axis.set_title(f'{capacity}, loop 4\n{title}. Error bar = sample std of 3 seeds, not a CI')
            axis.set_ylim(-0.05, 1.05)
        axes[0].legend()
        figure.tight_layout()
        figure.savefig(FIGURES / f'{metric}_loop4_by_group.png', dpi=140)
        plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for axis, capacity in zip(axes, CAPACITIES):
        for group in GROUPS:
            means, stds = [], []
            for loop in range(13):
                values = [row['semantic_fs'] for row in curves if row['capacity'] == capacity and row['group'] == group and row['n'] == 128 and row['loop'] == loop]
                means.append(np.mean(values))
                stds.append(sample_std(values))
            axis.plot(range(13), means, label=group)
            axis.fill_between(range(13), np.array(means) - np.array(stds), np.array(means) + np.array(stds), alpha=0.15)
        axis.axvline(4, color='black', linewidth=0.6)
        axis.set_title(f'{capacity} n=128 Semantic FS by loop\nband = sample std of 3 seeds, not a CI')
        axis.set_xlabel('loop (0 = initial state)')
        axis.legend()
    figure.tight_layout()
    figure.savefig(FIGURES / 'semantic_fs_curves_n128.png', dpi=140)
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for axis, capacity in zip(axes, CAPACITIES):
        subset = [row for row in effects if row['capacity'] == capacity and row['n'] == 128 and row['loop'] == 4 and row['metric'] == 'semantic_fs']
        labels = [row['contrast'] for row in subset]
        axis.bar(range(len(subset)), [row['mean'] for row in subset], yerr=[row['sample_std'] for row in subset], capsize=3)
        axis.axhline(0, color='black', linewidth=0.6)
        axis.set_xticks(range(len(labels)), labels, rotation=20)
        axis.set_title(f'{capacity} n=128 loop 4 Semantic FS effects\nerror bar = sample std of 3 seeds, not a CI')
    figure.tight_layout()
    figure.savefig(FIGURES / 'factorial_semantic_fs_n128_loop4.png', dpi=140)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(6, 5))
    for capacity in CAPACITIES:
        xs = [row['exact_fs'] for row in summary if row['capacity'] == capacity and row['loop'] == 4]
        ys = [row['semantic_fs'] for row in summary if row['capacity'] == capacity and row['loop'] == 4]
        axis.scatter(xs, ys, label=capacity)
    axis.plot([0, 1], [0, 1], color='black', linewidth=0.5)
    axis.set_xlabel('Exact FS, loop 4, all test sizes')
    axis.set_ylabel('Semantic FS, loop 4, all test sizes')
    axis.set_title('Each point is one model, one test size')
    axis.legend()
    figure.tight_layout()
    figure.savefig(FIGURES / 'exact_vs_semantic_loop4.png', dpi=140)
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for axis, capacity in zip(axes, CAPACITIES):
        for group in GROUPS:
            rows = [row for row in strata if row['capacity'] == capacity and row['group'] == group and row['n'] == 128 and row['loop'] == 4 and row['kind'] == 'out_degree']
            order = ['0-0', '1-4', '5-8', '9-16', '17-32', '33-64', '65-1000000000']
            # Bins were stored as 0-0, 1-4, ... from the edges. Average seeds.
            labels, means = [], []
            bins = sorted({row['bin'] for row in rows}, key=lambda label: int(label.split('-')[0]))
            for label in bins:
                values = []
                for seed in SEEDS:
                    match = [row['semantic_joint_acc'] for row in rows if row['bin'] == label and row['seed'] == seed and row['semantic_joint_acc'] is not None]
                    if match:
                        values.append(match[0])
                if values:
                    labels.append(label)
                    means.append(np.mean(values))
            axis.plot(range(len(labels)), means, marker='o', label=group)
            axis.set_xticks(range(len(labels)), labels, rotation=30)
        axis.set_title(f'{capacity} n=128 loop 4 semantic joint by out-degree\nmean of 3 seeds')
        axis.legend()
    figure.tight_layout()
    figure.savefig(FIGURES / 'degree_semantic_joint_n128_loop4.png', dpi=140)
    plt.close(figure)


if __name__ == '__main__':
    main()
