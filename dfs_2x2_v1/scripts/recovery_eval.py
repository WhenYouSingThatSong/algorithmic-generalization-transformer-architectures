"""Matched counterfactual recovery evaluation of one checkpoint with the shared, hash-checked plans."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402

from core import EXPERIMENT_ROOT  # noqa: E402
from core.data import load_fixed, sequential_batches  # noqa: E402
from core.model import build_model  # noqa: E402
from core.recovery import evaluate_recovery  # noqa: E402
from core.runtime import resolve_device  # noqa: E402


def load_plan(n: int) -> dict:
    manifest = json.loads((EXPERIMENT_ROOT / 'data/recovery_plan_manifest.json').read_text())[str(n)]
    path = EXPERIMENT_ROOT / manifest['path']
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['sha256']:
        raise RuntimeError(f'recovery plan hash mismatch: {path}')
    return torch.load(path, weights_only=False)


def main(a: argparse.Namespace) -> None:
    device = resolve_device(a.device, a.stage)
    checkpoint = Path(a.checkpoint)
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    config = saved['config']
    model = build_model(config).to(device)
    model.load_state_dict(saved['model'])
    out_dir = checkpoint.parent if a.out_dir is None else Path(a.out_dir)
    for n in [int(x) for x in a.sizes.split(',')]:
        plan = load_plan(n)
        spec = config['data']['test'][n] if n in config['data']['test'] else config['data']['test'][str(n)]
        if plan['data_sha256'] != spec['sha256']:
            raise RuntimeError('plan was built for a different test split')
        batches = sequential_batches(load_fixed(spec), device, int(config['evaluation']['batch_size']), a.limit)
        table, summary = evaluate_recovery(model, batches, plan)
        np.savez_compressed(out_dir / f'recovery_{checkpoint.stem}_n{n}.npz', **table)
        (out_dir / f'recovery_{checkpoint.stem}_n{n}.json').write_text(json.dumps(dict(
            checkpoint=str(checkpoint), n=n, limit=a.limit, plan_seed=plan['seed'], summary=summary), indent=1))
        print(json.dumps(dict(n=n, rows=len(summary))), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--stage', default='smoke')
    p.add_argument('--device', default='cpu')
    p.add_argument('--sizes', default='32,64,128')
    p.add_argument('--limit', type=int)
    p.add_argument('--out-dir')
    main(p.parse_args())
