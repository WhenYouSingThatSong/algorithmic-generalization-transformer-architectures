"""Free-running test evaluation of one checkpoint on n=32/64/128 (never used for selection)."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core  # noqa: E402,F401
import torch  # noqa: E402

from core.data import load_fixed, sequential_batches  # noqa: E402
from core.evaluation import evaluate_free_rollout  # noqa: E402
from core.model import build_model  # noqa: E402
from core.runtime import resolve_device  # noqa: E402


def main(a: argparse.Namespace) -> None:
    device = resolve_device(a.device, a.stage)
    checkpoint = Path(a.checkpoint)
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    config = saved['config']
    model = build_model(config).to(device)
    model.load_state_dict(saved['model'])
    results = {}
    for n in [int(x) for x in a.sizes.split(',')]:
        spec = config['data']['test'][n] if n in config['data']['test'] else config['data']['test'][str(n)]
        batches = sequential_batches(load_fixed(spec), device, int(config['evaluation']['batch_size']), a.limit)
        results[n] = evaluate_free_rollout(model, batches, config, config['evaluation']['extra_loops'], a.parent_only)
        print(json.dumps(dict(n=n, **{k: results[n]['summary'][k] for k in ('core_exact', 'semantic_fs', 'pi_exact')})), flush=True)
    out = checkpoint.with_name(f'evaluation_{checkpoint.stem}.json') if a.out is None else Path(a.out)
    out.write_text(json.dumps(dict(checkpoint=str(checkpoint), epoch=saved.get('epoch'), limit=a.limit, results=results), indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--stage', default='smoke')
    p.add_argument('--device', default='cpu')
    p.add_argument('--sizes', default='32,64,128')
    p.add_argument('--limit', type=int)
    p.add_argument('--parent-only', action='store_true')
    p.add_argument('--out')
    main(p.parse_args())
