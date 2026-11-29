"""Test helpers: CPU only; historical code and checkpoints are only read."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import sys
from pathlib import Path
EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
NEW_ROOT = EXPERIMENT_ROOT.parent
sys.path[:0] = [str(EXPERIMENT_ROOT), str(NEW_ROOT)]
import torch
from core.contract import build_config
from core.data import load_fixed, take

CPU = torch.device('cpu')
OLD_RUNS = {
    'A_2L256': (NEW_ROOT/'runs/bfs_paper_aligned_v1/A_seed42/last.pt', 'aligned', 'A', '2L256', 'discrete'),
    'AL_4L384': (NEW_ROOT/'runs/bfs_phase2_v1/AL_seed42/last.pt', 'phase2', 'AL', '4L384', 'discrete'),
    'B_4L384': (NEW_ROOT/'runs/bfs_paper_aligned_v1/B_seed42/last.pt', 'aligned', 'B', '4L384', 'discrete'),
    'C_2L256': (NEW_ROOT/'runs/bfs_paper_aligned_v1/C_seed42/last.pt', 'aligned', 'C', '2L256', 'continuous'),
    'D_phase2_2L256': (NEW_ROOT/'runs/bfs_phase2_v1/D_seed42/last.pt', 'phase2', 'D', '2L256', 'continuous'),
}
NEW_GROUP_FOR_LATENT = {'discrete': 'A', 'continuous': 'C'}


def old_modules(kind: str):
    if str(NEW_ROOT/'bfs') not in sys.path:
        sys.path.append(str(NEW_ROOT/'bfs'))
    if kind == 'aligned':
        import clrs_bfs_aligned as top, clrs_bfs_v2 as core
    else:
        import clrs_bfs_phase2 as top, clrs_bfs_phase2_v2 as core
    return top, core


def fixed_test_batch(n: int = 32, count: int = 32, offset: int = 0) -> dict:
    data = load_fixed(build_config('4L384', 'A')['data']['test'][n])
    return take(data, torch.arange(offset, offset+count), CPU)


def train_batch(count: int = 32, offset: int = 0) -> dict:
    data = load_fixed(build_config('4L384', 'A')['data']['train'])
    return take(data, torch.arange(offset, offset+count), CPU)


def load_old_checkpoint(path: Path) -> dict:
    return torch.load(path, map_location='cpu', weights_only=False)
