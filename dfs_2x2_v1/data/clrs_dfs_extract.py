"""Convert CLRS `dfs` sampler feedback into compact batch-major integer arrays."""
import os
from typing import Dict, Iterator, List

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import numpy as np

from dfs_fields import (HINT_FIELDS, MASK_ONE_FIELDS, NODE_POINTER_FIELDS, DfsState,
                        to_ticks)

CLRS_ALGORITHM: str = 'dfs'
INT_DTYPE = np.int16


def collect_probes(probes: object) -> Dict[str, np.ndarray]:
    return {p.name: np.asarray(p.data) for p in probes}


def convert_hints(hints: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """CLRS hints are time-major [T, B, ...]; returned arrays are [B, T, ...]."""
    converted: Dict[str, np.ndarray] = {}
    for name in NODE_POINTER_FIELDS:
        converted[name] = np.rint(hints[name]).astype(INT_DTYPE)
    converted['color'] = hints['color'].argmax(-1).astype(np.int8)
    converted['d'] = to_ticks(hints['d']).astype(INT_DTYPE)
    converted['f'] = to_ticks(hints['f']).astype(INT_DTYPE)
    for name in MASK_ONE_FIELDS:
        assert np.all(hints[name].sum(-1) == 1), f'{name} is not mask_one'
        converted[name] = hints[name].argmax(-1).astype(INT_DTYPE)
    converted['time'] = to_ticks(hints['time']).astype(INT_DTYPE)
    return {k: np.swapaxes(v, 0, 1) for k, v in converted.items()}


def convert_feedback(feedback: object) -> Dict[str, np.ndarray]:
    inputs: Dict[str, np.ndarray] = collect_probes(feedback.features.inputs)
    outputs: Dict[str, np.ndarray] = collect_probes(feedback.outputs)
    arrays: Dict[str, np.ndarray] = convert_hints(collect_probes(feedback.features.hints))
    arrays['A'] = (inputs['A'] != 0)
    arrays['pos'] = inputs['pos'].astype(np.float32)
    arrays['pi'] = np.rint(outputs['pi']).astype(INT_DTYPE)
    arrays['lengths'] = np.asarray(feedback.features.lengths).astype(INT_DTYPE)
    return arrays


def stream_clrs_dfs(node_count: int, count: int, seed: int, chunk: int) -> Iterator[Dict[str, np.ndarray]]:
    """Single-seed CLRS stream; identical graphs to num_samples=count pre-generation."""
    import clrs
    sampler, _ = clrs.build_sampler(CLRS_ALGORITHM, num_samples=-1, length=node_count,
                                    seed=seed, track_max_steps=False)
    for start in range(0, count, chunk):
        yield convert_feedback(sampler.next(min(chunk, count - start)))


def concatenate_chunks(chunks: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    return {k: np.concatenate([c[k] for c in chunks], 0) for k in chunks[0]}


def read_state(arrays: Dict[str, np.ndarray], graph: int, step: int) -> DfsState:
    values: Dict[str, object] = {}
    for name in HINT_FIELDS:
        value: np.ndarray = arrays[name][graph, step]
        values[name] = value.astype(np.int64) if value.ndim else int(value)
    return DfsState(**values)
