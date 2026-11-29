"""Generate, independently verify and store a fixed CLRS dfs dataset split.

Every graph's full CLRS hint trace is compared with the independent transition
function, and its final state with the order-free semantic validator, before
the compressed split is written. Existing files are never overwritten.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clrs_dfs_extract import concatenate_chunks, read_state, stream_clrs_dfs  # noqa: E402
from dfs_fields import HINTS_PER_NODE, Phase  # noqa: E402
from dfs_reference import run_reference_dfs  # noqa: E402
from dfs_semantics import check_dfs_parents, check_dfs_timestamps  # noqa: E402

CHUNK_SIZE: int = 1000
DATA_FORMAT_VERSION: str = 'dfs_2x2_v1_npz_1'


def verify_graph(arrays: Dict[str, np.ndarray], graph: int) -> np.ndarray:
    """Raise on any mismatch; return derived phase labels for the trace."""
    trace = run_reference_dfs(arrays['A'][graph])
    assert len(trace.states) == int(arrays['lengths'][graph]), f'length mismatch at graph {graph}'
    for step, expected in enumerate(trace.states):
        assert expected.equals(read_state(arrays, graph, step)), f'trace mismatch graph {graph} step {step}'
    last = trace.states[-1]
    assert np.array_equal(last.pi_h, arrays['pi'][graph]), f'output mismatch at graph {graph}'
    assert check_dfs_timestamps(arrays['A'][graph], last.pi_h, last.d, last.f).is_legal()
    assert check_dfs_parents(arrays['A'][graph], last.pi_h).is_legal()
    return np.asarray([int(p) for p in trace.phases], dtype=np.int8)


def verify_split(arrays: Dict[str, np.ndarray], node_count: int) -> np.ndarray:
    assert np.all(arrays['lengths'] == HINTS_PER_NODE * node_count)
    assert np.allclose(arrays['pos'], np.arange(node_count) / node_count)
    return np.stack([verify_graph(arrays, g) for g in range(len(arrays['pi']))])


def read_clrs_revision() -> str:
    import clrs
    root: Path = Path(clrs.__file__).resolve().parents[1]
    try:
        return subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return f'no git; package at {root}'


def build_metadata(arguments: argparse.Namespace, arrays: Dict[str, np.ndarray], seconds: float) -> Dict[str, object]:
    return dict(
        format=DATA_FORMAT_VERSION, algorithm='dfs', n=arguments.n, count=arguments.count,
        seed=arguments.seed, split=arguments.split, sampler='clrs.build_sampler(dfs, num_samples=-1, '
        'track_max_steps=False) streamed in chunks; identical to num_samples=count pre-generation',
        sampler_kwargs={}, graph_distribution='directed Erdos-Renyi p=0.5 with self-loops (DfsSampler default)',
        clrs_revision=read_clrs_revision(), tick=0.01, verification='reference trace equality, '
        'output equality, order-free timestamp and parent legality on every graph',
        phase_counts={p.name: int(np.sum(arrays['phase'] == int(p))) for p in Phase},
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), seconds=seconds)


def main(arguments: argparse.Namespace) -> None:
    output: Path = Path(arguments.out)
    if output.exists():
        raise FileExistsError(f'refusing to overwrite {output}')
    start: float = time.time()
    chunks: List[Dict[str, np.ndarray]] = list(stream_clrs_dfs(arguments.n, arguments.count, arguments.seed, CHUNK_SIZE))
    arrays: Dict[str, np.ndarray] = concatenate_chunks(chunks)
    arrays['phase'] = verify_split(arrays, arguments.n)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path = output.with_name(output.stem + '.tmp.npz')
    np.savez_compressed(temporary, **arrays)
    temporary.replace(output)
    metadata: Dict[str, object] = build_metadata(arguments, arrays, time.time() - start)
    metadata['sha256'] = hashlib.sha256(output.read_bytes()).hexdigest()
    metadata['bytes'] = output.stat().st_size
    output.with_suffix('.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', required=True)
    parser.add_argument('--n', type=int, required=True)
    parser.add_argument('--count', type=int, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--out', required=True)
    main(parser.parse_args())
