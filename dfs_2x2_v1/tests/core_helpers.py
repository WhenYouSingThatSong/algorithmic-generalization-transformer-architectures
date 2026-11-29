"""Shared helpers for the free-running core tests: CPU only, read-only data, small batches."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import sys
from pathlib import Path
from typing import Dict

EXPERIMENT_ROOT: Path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT_ROOT))
import core  # noqa: E402,F401
import torch  # noqa: E402

from core.contract import build_config  # noqa: E402
from core.data import load_unverified, take  # noqa: E402
from core.model import build_model  # noqa: E402

CPU: torch.device = torch.device('cpu')
SMOKE_N32: Path = EXPERIMENT_ROOT / 'runs/smoke_data/smoke_n32.npz'
torch.set_num_threads(4)


def small_batch(count: int = 2, offset: int = 0, path: Path = SMOKE_N32) -> Dict[str, torch.Tensor]:
    return take(load_unverified(path), torch.arange(offset, offset + count), CPU)


def model_for(group: str, capacity: str = '2L256', seed: int = 0):
    torch.manual_seed(seed)
    config = build_config(capacity, group)
    return build_model(config), config


def truncate(batch: Dict[str, torch.Tensor], hints: int) -> Dict[str, torch.Tensor]:
    """Keep the first `hints` hints (unit tests only; real batches always keep all 3n)."""
    out = dict(batch)
    for key in ('pi_h', 's_prev', 'color', 'd', 'f', 's', 'u', 'v', 's_last', 'time', 'phase'):
        out[key] = batch[key][:, :hints]
    out['lengths'] = torch.full_like(batch['lengths'], hints)
    return out
