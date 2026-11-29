"""Loop 0..T free-running trajectories with exact/semantic metrics and loop-to-loop transitions."""
import argparse
import sys
from pathlib import Path
EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXPERIMENT_ROOT), str(EXPERIMENT_ROOT.parent)]
import numpy as np
import torch
from core.data import load_fixed, sequential_batches
from core.evaluation import evaluate_trajectories
from core.runtime import STAGES, resolve_device
from scripts.common import load_run, write_new


def main(a: argparse.Namespace) -> None:
    device = resolve_device(a.device, a.stage)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('medium')
    run = Path(a.run)
    model, config = load_run(run, device)
    loops = a.loops or int(config['evaluation']['loops'])
    for n in a.sizes or config['evaluation']['sizes']:
        data = load_fixed(config['data']['test'][int(n)])
        batches = sequential_batches(data, device, int(config['evaluation']['batch_size']), a.limit)
        curve, arrays = evaluate_trajectories(model, batches, loops, keep_arrays=True)
        write_new(run/'eval'/f'trajectory_metrics_n{n}.json', dict(n=n, loops=loops, limit=a.limit, curve=curve))
        np.savez_compressed(run/'eval'/f'trajectories_n{n}.npz', **arrays)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--stage', choices=STAGES, default='smoke')
    p.add_argument('--device', default='cpu')
    p.add_argument('--sizes', type=int, nargs='+')
    p.add_argument('--loops', type=int)
    p.add_argument('--limit', type=int)
    main(p.parse_args())
