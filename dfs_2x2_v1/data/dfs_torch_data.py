"""Load a verified dfs split (.npz) into torch tensors and slice batches."""
import json
from pathlib import Path
from typing import Dict

import numpy as np
import torch

TENSOR_KEYS: tuple = ('A', 'pos', 'pi_h', 's_prev', 'color', 'd', 'f', 's', 'u', 'v', 's_last', 'time',
                      'pi', 'lengths', 'phase')


def load_split(path: Path) -> Dict[str, torch.Tensor]:
    path = Path(path)
    metadata: Dict[str, object] = json.loads(path.with_suffix('.json').read_text())
    with np.load(path) as archive:
        tensors: Dict[str, torch.Tensor] = {k: torch.from_numpy(archive[k].astype(np.int64)
                                                                if archive[k].dtype in (np.int8, np.int16)
                                                                else archive[k]) for k in TENSOR_KEYS}
    assert len(tensors['pi']) == metadata['count']
    return tensors


def slice_batch(split: Dict[str, torch.Tensor], indices: torch.Tensor, device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v[indices].to(device) for k, v in split.items()}
