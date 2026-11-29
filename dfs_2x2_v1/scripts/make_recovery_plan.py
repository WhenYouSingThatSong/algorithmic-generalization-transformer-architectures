"""Pre-generate the shared counterfactual intervention plans (one per test size) and their manifest."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core  # noqa: E402,F401
import torch  # noqa: E402

from core import EXPERIMENT_ROOT  # noqa: E402
from core.contract import build_config  # noqa: E402
from core.data import load_fixed  # noqa: E402
from core.recovery import make_plan  # noqa: E402

PLAN_SEED_BASE: int = 1_300_000


def main(a: argparse.Namespace) -> None:
    config = build_config('2L256', 'A')
    out_dir = EXPERIMENT_ROOT / 'data'
    manifest = {}
    for n in (32, 64, 128):
        path = out_dir / f'recovery_plan_n{n}.pt'
        if path.exists() and not a.rewrite:
            raise FileExistsError(f'refusing to overwrite {path}')
        spec = config['data']['test'][n]
        plan = make_plan(load_fixed(spec), PLAN_SEED_BASE + n)
        plan['data_sha256'] = spec['sha256']
        torch.save(plan, path)
        manifest[n] = dict(path=str(path.relative_to(EXPERIMENT_ROOT)), seed=PLAN_SEED_BASE + n, data_sha256=spec['sha256'],
                           sha256=hashlib.sha256(path.read_bytes()).hexdigest(), conditions=plan['conditions'])
        print(json.dumps({n: manifest[n]['sha256']}), flush=True)
    (out_dir / 'recovery_plan_manifest.json').write_text(json.dumps(manifest, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--rewrite', action='store_true')
    main(p.parse_args())
