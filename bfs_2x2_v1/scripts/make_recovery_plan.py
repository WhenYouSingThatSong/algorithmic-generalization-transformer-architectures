"""Create the shared recovery plans once; every group and capacity reads the same files."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXPERIMENT_ROOT), str(EXPERIMENT_ROOT.parent)]
import torch
from core.contract import build_config
from core.data import load_fixed, sha256_file
from core.recovery import make_plan

PLAN_SEED: int = 6062027
DATA_DIR: Path = EXPERIMENT_ROOT/'data'


def main(a: argparse.Namespace) -> None:
    config = build_config('4L384', 'A')
    manifest = {}
    for n in (32, 64, 128):
        spec = config['data']['test'][n]
        plan = make_plan(load_fixed(spec), PLAN_SEED+n)
        plan.update(n=n, dataset=spec)
        path = DATA_DIR/f'recovery_plan_n{n}.pt'
        if path.exists() and not a.verify:
            raise FileExistsError(f'{path} exists; use --verify to check it is reproducible')
        if a.verify:
            saved = torch.load(path, weights_only=False)
            assert all(torch.equal(saved[k], plan[k]) if torch.is_tensor(plan[k]) else saved[k] == plan[k] for k in plan)
        else:
            torch.save(plan, path)
        manifest[n] = dict(path=path.name, sha256=sha256_file(path), seed=PLAN_SEED+n, graphs=len(plan['target']),
                           injection_loop=plan['injection_loop'], post_loops=plan['post_loops'],
                           target_depth_histogram={int(d): int((plan['target_depth'] == d).sum()) for d in plan['target_depth'].unique()})
    manifest_path = DATA_DIR/'recovery_plan_manifest.json'
    if a.verify:
        assert json.loads(manifest_path.read_text()) == json.loads(json.dumps(manifest))
        print('RECOVERY_PLAN_VERIFIED')
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--verify', action='store_true')
    main(p.parse_args())
