"""Read-only, hash-verified access to the historical fixed BFS datasets."""
import hashlib
from pathlib import Path
from typing import Any
import torch
from core.contract import NEW_ROOT

Batch = dict[str, torch.Tensor]
_VERIFIED: set[Path] = set()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(8*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_fixed(spec: dict[str, Any]) -> Batch:
    path = NEW_ROOT/spec['path']
    if path not in _VERIFIED:
        if sha256_file(path) != spec['sha256']:
            raise RuntimeError(f'fixed dataset hash mismatch: {path}')
        _VERIFIED.add(path)
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved['meta'] != spec['meta']:
        raise RuntimeError(f'fixed dataset meta mismatch: {path}')
    return saved['data']


def take(data: Batch, indices: torch.Tensor, device: torch.device) -> Batch:
    result = {k: (v[:, indices] if k in ('pi', 'reach') else v[indices]).to(device) for k, v in data.items()}
    horizon = int(result['lengths'].max())
    result['pi'] = result['pi'][:horizon]
    result['reach'] = result['reach'][:horizon]
    return result


def sequential_batches(data: Batch, device: torch.device, batch_size: int, limit: int | None = None) -> list[Batch]:
    count = len(data['s']) if limit is None else min(limit, len(data['s']))
    return [take(data, torch.arange(i, min(i+batch_size, count)), device) for i in range(0, count, batch_size)]


def graph_count(data: Batch) -> int:
    return len(data['s'])
