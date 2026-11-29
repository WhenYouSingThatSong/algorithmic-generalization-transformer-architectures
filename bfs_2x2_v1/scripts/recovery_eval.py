"""Matched recovery evaluation from the shared plan; optional static-input-off intervention."""
import argparse
import json
import sys
from pathlib import Path
EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXPERIMENT_ROOT), str(EXPERIMENT_ROOT.parent)]
import torch
from core.data import load_fixed, sequential_batches, sha256_file
from core.recovery import evaluate_recovery
from core.runtime import STAGES, resolve_device
from scripts.common import load_run, write_new

DATA_DIR: Path = EXPERIMENT_ROOT/'data'


def load_plan(n: int, limit: int | None) -> dict:
    manifest = json.loads((DATA_DIR/'recovery_plan_manifest.json').read_text())[str(n)]
    path = DATA_DIR/manifest['path']
    if sha256_file(path) != manifest['sha256']:
        raise RuntimeError(f'recovery plan hash mismatch: {path}')
    plan = torch.load(path, weights_only=False)
    if limit is not None:
        plan['target'] = plan['target'][:limit]
    return plan


def main(a: argparse.Namespace) -> None:
    device = resolve_device(a.device, a.stage)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('medium')
    run = Path(a.run)
    model, config = load_run(run, device)
    for n in a.sizes:
        plan = load_plan(n, a.limit)
        batches = sequential_batches(load_fixed(config['data']['test'][n]), device, int(config['evaluation']['batch_size']), a.limit)
        results = [r for op in a.operations for r in evaluate_recovery(model, batches, plan, op, tuple(a.static_off))]
        write_new(run/'eval'/f'recovery_n{n}.json', dict(n=n, limit=a.limit, plan_seed=plan['seed'],
                  injection_loop=plan['injection_loop'], post_loops=plan['post_loops'], results=results))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--stage', choices=STAGES, default='smoke')
    p.add_argument('--device', default='cpu')
    p.add_argument('--sizes', type=int, nargs='+', default=[32, 64, 128])
    p.add_argument('--operations', nargs='+', default=['swap', 'onehot'], choices=['swap', 'onehot'])
    p.add_argument('--static-off', type=lambda v: v == 'true', nargs='+', default=[False, True])
    p.add_argument('--limit', type=int)
    main(p.parse_args())
