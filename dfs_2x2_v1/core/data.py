"""Hash-verified, read-only access to the fixed DFS splits; compact in memory, converted per batch."""
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np
import torch

from core import EXPERIMENT_ROOT

Batch = Dict[str, torch.Tensor]
HINT_LONG_KEYS: tuple = ('pi_h', 's_prev', 'color', 's', 'u', 'v', 's_last', 'phase')
HINT_FLOAT_KEYS: tuple = ('d', 'f', 'time')
STATIC_KEYS: tuple = ('A', 'pos', 'pi', 'lengths')
_VERIFIED: Set[Path] = set()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_arrays(path: Path) -> Batch:
    with np.load(path) as archive:
        return {k: torch.from_numpy(archive[k]) for k in HINT_LONG_KEYS + HINT_FLOAT_KEYS + STATIC_KEYS}


def load_fixed(spec: Dict[str, Any]) -> Batch:
    path: Path = EXPERIMENT_ROOT / spec['path']
    if path not in _VERIFIED:
        if sha256_file(path) != spec['sha256']:
            raise RuntimeError(f'fixed dataset hash mismatch: {path}')
        _VERIFIED.add(path)
    meta: Dict[str, Any] = json.loads(path.with_suffix('.json').read_text())
    if {k: meta[k] for k in spec['meta']} != spec['meta']:
        raise RuntimeError(f'fixed dataset meta mismatch: {path}')
    return read_arrays(path)


def load_unverified(path: Path) -> Batch:
    """Smoke/test helper for splits that are not part of the contract (e.g. runs/smoke_data)."""
    return read_arrays(Path(path))


def convert(key: str, value: torch.Tensor) -> torch.Tensor:
    if key in HINT_LONG_KEYS or key in ('pi', 'lengths'):
        return value.long()
    return value.float()


def take(data: Batch, indices: torch.Tensor, device: torch.device) -> Batch:
    batch: Batch = {k: convert(k, v[indices]).to(device) for k, v in data.items()}
    lengths: torch.Tensor = batch['lengths']
    if not bool((lengths == lengths[0]).all()) or int(lengths[0]) != batch['pi_h'].shape[1]:
        raise ValueError('DFS batches must have one constant trajectory length (3n hints) and no padding')
    return batch


def sequential_batches(data: Batch, device: torch.device, batch_size: int, limit: Optional[int] = None) -> List[Batch]:
    count: int = len(data['A']) if limit is None else min(limit, len(data['A']))
    return [take(data, torch.arange(i, min(i + batch_size, count)), device) for i in range(0, count, batch_size)]


def graph_count(data: Batch) -> int:
    return len(data['A'])
