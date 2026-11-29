"""Read-only audit of the 24 formal checkpoints before test evaluation."""
import hashlib
import json
import sys
from pathlib import Path
EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(EXPERIMENT_ROOT), str(EXPERIMENT_ROOT.parent)]
import torch
from core.contract import EXPECTED_FACTORS, build_config, canonical_hash
from core.data import load_fixed, sha256_file

RUNS: Path = EXPERIMENT_ROOT / 'runs'
EXPECTED_CONTRACT: str = '58df03cf26d1fc00232d935cadf021b80118ff8caf73db553fb0c32f9810cd34'
CAPACITIES: tuple[str, ...] = ('2L256', '4L384')
GROUPS: tuple[str, ...] = ('A', 'B', 'C', 'D')
SEEDS: tuple[int, ...] = (42, 1234, 2025)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    failures: list[str] = []
    rows: list[dict] = []
    expected = [f'{capacity}_{group}_seed{seed}' for capacity in CAPACITIES for group in GROUPS for seed in SEEDS]
    present = sorted(path.name for path in RUNS.iterdir() if path.is_dir())
    if present != sorted(expected):
        failures.append(f'directory set {present} != {sorted(expected)}')
    reference = build_config('4L384', 'A')
    data_rows = []
    for split, spec in (('train', reference['data']['train']), ('validation', reference['data']['validation'])):
        data = load_fixed(spec)
        data_rows.append(dict(split=split, path=spec['path'], sha256=spec['sha256'], graphs=len(data['s']), n=int(data['s'].shape[-1])))
    for n, spec in reference['data']['test'].items():
        data = load_fixed(spec)
        final = data['final_reach'] > 0.5
        # Reachability is checked later on a sample inside the evaluator; here only hash and shape.
        data_rows.append(dict(split=f'test_n{n}', path=spec['path'], sha256=spec['sha256'], graphs=len(data['s']), n=int(data['s'].shape[-1]),
                              final_reach_rate=float(final.float().mean())))
        if len(data['s']) != 1024 or int(data['s'].shape[-1]) != int(n):
            failures.append(f'test n={n} shape {tuple(data["s"].shape)}')
    for name in expected:
        run = RUNS / name
        done = (run / 'DONE').read_text().strip() if (run / 'DONE').exists() else ''
        if (run / 'FAILED').exists():
            failures.append(f'{name} has FAILED')
        if done != '100 epochs, 156300 updates':
            failures.append(f'{name} DONE={done!r}')
        config = json.loads((run / 'config.json').read_text())
        capacity, group, seed_text = name.split('_')[0], name.split('_')[1], name.split('_')[2]
        seed = int(seed_text.removeprefix('seed'))
        built = build_config(capacity, group)
        saved_core = {key: config[key] for key in built if key not in ('shared_contract_sha256', 'backbone_sha256')}
        built_core = {key: built[key] for key in built if key not in ('shared_contract_sha256', 'backbone_sha256')}
        # JSON stores the test-size keys as strings; the in-memory contract uses ints. Same three datasets.
        saved_core['data']['test'] = {int(key): value for key, value in saved_core['data']['test'].items()}
        if canonical_hash(saved_core) != canonical_hash(built_core):
            failures.append(f'{name} config differs from the frozen contract')
        latent, correction = EXPECTED_FACTORS[group]
        checks = {
            'group': config['group'] == group,
            'latent': config['latent'] == latent,
            'self_correction': config['self_correction'] is correction,
            'capacity': config['capacity'] == capacity,
            'seed': config['run']['seed'] == seed,
            'stage': config['run']['stage'] == 'formal',
            'contract': config['shared_contract_sha256'] == EXPECTED_CONTRACT,
            'epochs': config['optimization']['epochs'] == 100,
            'updates': config['optimization']['total_updates'] == 156300,
            'lr': config['optimization']['lr'] == 0.001,
            'clip': config['optimization']['gradient_clip'] == 'none',
            'rollout': config['rollout']['mode'] == 'free_running',
            'loops': config['evaluation']['loops'] == 12,
            'train_limit': config['run']['train_limit'] is None,
        }
        if not all(checks.values()):
            failures.append(f'{name} config checks { {k: v for k, v in checks.items() if not v} }')
        checkpoint = torch.load(run / 'last.pt', map_location='cpu', weights_only=False)
        if checkpoint['epoch'] != 100 or checkpoint['global_step'] != 156300:
            failures.append(f'{name} checkpoint epoch/step {checkpoint["epoch"]} {checkpoint["global_step"]}')
        if checkpoint['config']['group'] != group or checkpoint['config']['run']['seed'] != seed or checkpoint['config']['run']['stage'] != 'formal':
            failures.append(f'{name} checkpoint config mismatch')
        lines = (run / 'metrics.jsonl').read_text().splitlines()
        epochs = [json.loads(line) for line in lines if '"epoch_complete"' in line]
        last = epochs[-1]
        loss = last['train_loss']
        if last['epoch'] != 100 or last['global_step'] != 156300 or loss != loss or loss in (float('inf'), float('-inf')):
            failures.append(f'{name} final metrics epoch={last["epoch"]} step={last["global_step"]} loss={loss}')
        rows.append(dict(run=name, capacity=capacity, group=group, seed=seed, latent=latent, self_correction=correction,
                         done=done, epoch=checkpoint['epoch'], global_step=checkpoint['global_step'],
                         train_loss=loss, seconds=checkpoint['seconds'], checkpoint_sha256=file_sha256(run / 'last.pt'),
                         config_sha256=file_sha256(run / 'config.json')))
    payload = dict(run_count=len(rows), failures=failures, runs=rows, data=data_rows, contract=EXPECTED_CONTRACT)
    print(json.dumps(dict(run_count=len(rows), failures=failures, data=data_rows), indent=2))
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if out is not None and not failures:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
