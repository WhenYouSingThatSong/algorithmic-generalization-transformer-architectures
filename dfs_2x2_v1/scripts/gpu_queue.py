"""GPU queue for precheck (1 epoch, seed 42) or formal (24 runs).

Refuses to launch without DFS2X2_GPU_APPROVAL=<stage>, and refuses while the BFS 2x2 queue is alive so the
two never compete for memory. --dry-run only prints the commands.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import EXPERIMENT_ROOT  # noqa: E402
from core.contract import CAPACITIES, GROUPS, build_config  # noqa: E402
from core.runtime import APPROVAL_ENV, STAGE_DIRS  # noqa: E402

PYTHON: str = '/data/cuiyuehan/conda/envs/clrs-new/bin/python'
MIN_FREE_MIB: Dict[str, int] = {'2L256': 20000, '4L384': 40000}
MEMORY_FRACTION: Dict[str, float] = {'2L256': .25, '4L384': .5}
BFS_QUEUE_MARKER: str = 'bfs_2x2_v1'


def jobs(stage: str, capacities: List[str]) -> List[Dict]:
    seeds = [42] if stage == 'precheck' else build_config('4L384', 'A')['seeds']
    return [dict(capacity=c, group=g, seed=s, out=str(STAGE_DIRS[stage] / f'{c}_{g}_seed{s}'))
            for c in capacities for g in GROUPS for s in seeds]


def is_bfs_queue_running() -> bool:
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            cmdline = (proc / 'cmdline').read_bytes().replace(b'\0', b' ').decode()
            cwd = os.readlink(proc / 'cwd')
        except (OSError, PermissionError):
            continue
        if 'gpu_queue.py' in cmdline and BFS_QUEUE_MARKER in cwd:
            return True
    return False


def free_gpu(busy: Set[int], capacity: str) -> Optional[int]:
    rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    choices = [tuple(map(int, r.split(','))) for r in rows.strip().splitlines()]
    choices = [c for c in choices if c[1] >= MIN_FREE_MIB[capacity] and c[0] not in busy]
    return min(choices, key=lambda c: (c[2], -c[1]))[0] if choices else None


def command(stage: str, job: Dict) -> List[str]:
    cmd = [PYTHON, '-u', str(EXPERIMENT_ROOT / 'scripts/train.py'), '--stage', stage, '--device', 'cuda',
           '--memory-fraction', str(MEMORY_FRACTION[job['capacity']]),
           '--capacity', job['capacity'], '--group', job['group'], '--seed', str(job['seed']), '--out', job['out']]
    return cmd + (['--epochs', '1'] if stage == 'precheck' else [])


def main(a: argparse.Namespace) -> None:
    pending = [j for j in jobs(a.stage, a.capacity or list(CAPACITIES)) if not (Path(j['out']) / 'DONE').exists()]
    if a.dry_run:
        print(json.dumps([command(a.stage, j) for j in pending], indent=1))
        return
    if os.environ.get(APPROVAL_ENV) != a.stage:
        raise PermissionError(f'{APPROVAL_ENV}={a.stage} is required to launch GPU jobs')
    running: Dict[int, tuple] = {}
    env = os.environ.copy() | dict(OMP_NUM_THREADS='2', JAX_PLATFORMS='cpu')
    while pending or running:
        for gpu, (proc, job) in list(running.items()):
            if proc.poll() is not None:
                running.pop(gpu)
                if proc.returncode:
                    (Path(job['out']) / 'FAILED').write_text(str(proc.returncode))
                    raise SystemExit(f'job failed: {job}')
        can_start = pending and len(running) < a.max_parallel and (a.ignore_bfs_queue or not is_bfs_queue_running())
        gpu = free_gpu(set(running), pending[0]['capacity']) if can_start else None
        if gpu is not None:
            job = pending.pop(0)
            Path(job['out']).mkdir(parents=True, exist_ok=True)
            log = (Path(job['out']) / 'console.log').open('a')
            running[gpu] = (subprocess.Popen(command(a.stage, job), cwd=EXPERIMENT_ROOT, env=env | dict(CUDA_VISIBLE_DEVICES=str(gpu)),
                                             stdout=log, stderr=subprocess.STDOUT), job)
            print(json.dumps(dict(event='started', gpu=gpu, **job)), flush=True)
        time.sleep(30)
    print('QUEUE_FINISHED', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=['precheck', 'formal'], required=True)
    p.add_argument('--max-parallel', type=int, default=8)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--capacity', choices=CAPACITIES, action='append')
    p.add_argument('--ignore-bfs-queue', action='store_true')
    main(p.parse_args())
