"""Aggregate runs: per-cell mean/std, paired B-A and D-C differences per seed, and the 2x2 interaction."""
import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXPERIMENT_ROOT), str(EXPERIMENT_ROOT.parent)]


def last_epoch(run: Path) -> dict:
    records = [json.loads(l) for l in (run/'metrics.jsonl').read_text().splitlines() if '"epoch_complete"' in l]
    return records[-1] if records else {}


def run_metrics(run: Path) -> dict:
    config = json.loads((run/'config.json').read_text())
    epoch = last_epoch(run)
    metrics = dict(val_semantic_fs=epoch.get('validation', {}).get('semantic_fs'), val_loss=epoch.get('validation', {}).get('loss'),
                   train_loss=epoch.get('train_loss'))
    for path in sorted((run/'eval').glob('trajectory_metrics_n*.json')):
        payload = json.loads(path.read_text())
        metrics[f'semantic_fs_n{payload["n"]}_final_loop'] = payload['curve'][-1]['semantic_fs_rate']
        metrics[f'exact_fs_n{payload["n"]}_final_loop'] = payload['curve'][-1]['exact_fs_rate']
    for path in sorted((run/'eval').glob('recovery_n*.json')):
        payload = json.loads(path.read_text())
        for result in payload['results']:
            if result['operation'] == 'swap' and not result['static_off'] and result['condition'] == 'both':
                final = result['curve'][-1]
                prefix = f'{result["start"]}_n{payload["n"]}'
                metrics[f'recovery_{prefix}'] = final['recovery_rate']
                metrics[f'retention_{prefix}'] = final['retention_dirty']
                metrics[f'child_propagation_{prefix}'] = final['child_propagation']
    return dict(capacity=config['capacity'], group=config['group'], seed=config['run']['seed'], metrics=metrics)


def describe(values: list[float]) -> dict:
    values = [v for v in values if v is not None]
    return dict(mean=statistics.mean(values) if values else None, std=statistics.stdev(values) if len(values) > 1 else None, n=len(values))


def summarize(rows: list[dict]) -> dict:
    cells: dict = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        cells[row['capacity']][row['group']][row['seed']] = row['metrics']
    out: dict = {}
    for capacity, groups in cells.items():
        names = sorted({k for g in groups.values() for m in g.values() for k in m})
        cap: dict = dict(cells={}, paired={})
        for group, seeds in groups.items():
            cap['cells'][group] = {k: describe([m.get(k) for m in seeds.values()]) for k in names}
        seeds = sorted(set.intersection(*(set(groups.get(g, {})) for g in 'ABCD'))) if all(g in groups for g in 'ABCD') else []
        for name in names:
            diffs = defaultdict(list)
            for seed in seeds:
                v = {g: groups[g][seed].get(name) for g in 'ABCD'}
                if None in v.values():
                    continue
                diffs['B_minus_A'].append(v['B']-v['A'])
                diffs['D_minus_C'].append(v['D']-v['C'])
                diffs['C_minus_A'].append(v['C']-v['A'])
                diffs['interaction'].append((v['D']-v['C'])-(v['B']-v['A']))
            cap['paired'][name] = {k: describe(d) for k, d in diffs.items()}
        cap['paired_seeds'] = seeds
        out[capacity] = cap
    return out


def main(a: argparse.Namespace) -> None:
    root = Path(a.root)
    rows = [run_metrics(r) for r in sorted(root.iterdir()) if (r/'DONE').exists()]
    payload = dict(root=str(root), runs=len(rows), summary=summarize(rows), rows=rows)
    Path(a.out).write_text(json.dumps(payload, indent=2))
    print(json.dumps(dict(runs=len(rows), out=a.out)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--out', required=True)
    main(p.parse_args())
