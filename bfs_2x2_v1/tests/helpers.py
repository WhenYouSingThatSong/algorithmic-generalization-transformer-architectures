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
def fixed_test_batch(n: int = 32, count: int = 32, offset: int = 0) -> dict:
    data = load_fixed(build_config('4L384', 'A')['data']['test'][n])
    return take(data, torch.arange(offset, offset+count), CPU)


def train_batch(count: int = 32, offset: int = 0) -> dict:
    data = load_fixed(build_config('4L384', 'A')['data']['train'])
    return take(data, torch.arange(offset, offset+count), CPU)

