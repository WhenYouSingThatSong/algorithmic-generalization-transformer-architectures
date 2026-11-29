"""CPU smoke: 8 short trainings (both capacities x ABCD, seed 42), evaluation, recovery, resume and summary.

Uses the locked contract unchanged except for size limits; outputs go to bfs_2x2_v1/smoke/ only.
"""
import fcntl
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
SMOKE = EXPERIMENT_ROOT/'smoke'
PYTHON = sys.executable
LIMITS = ['--train-limit', '1024', '--epochs', '2', '--val-limit', '64']
ENV = {k: v for k, v in os.environ.items() if k != 'BFS2X2_GPU_APPROVAL'} | dict(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', OMP_NUM_THREADS='2')


def run(args: list[str], expect_ok: bool = True) -> subprocess.CompletedProcess:
    result = subprocess.run([PYTHON, *args], cwd=EXPERIMENT_ROOT, env=ENV, capture_output=True, text=True)
    if expect_ok and result.returncode:
        raise RuntimeError(f'{args}\n{result.stderr[-3000:]}')
    return result


def epochs(out: Path) -> list[dict]:
    return [json.loads(l) for l in (out/'metrics.jsonl').read_text().splitlines() if '"epoch_complete"' in l]


def main() -> None:
    lock = (EXPERIMENT_ROOT/'reports'/'.smoke.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if SMOKE.exists():
        shutil.rmtree(SMOKE)
    SMOKE.mkdir()
    report: dict = dict(runs={})
    jobs = [(c, g) for c in ('4L384', '2L256') for g in 'ABCD']
    procs = {}
    for capacity, group in jobs:
        out = SMOKE/f'{capacity}_{group}_seed42'
        procs[out] = subprocess.Popen([PYTHON, 'scripts/train.py', '--stage', 'smoke', '--capacity', capacity, '--group', group,
                                       '--seed', '42', '--out', str(out), *LIMITS], cwd=EXPERIMENT_ROOT, env=ENV,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    for out, proc in procs.items():
        _, err = proc.communicate()
        if proc.returncode:
            raise RuntimeError(f'{out}\n{err[-3000:]}')
    evaluations = {}
    for capacity, group in jobs:
        out = SMOKE/f'{capacity}_{group}_seed42'
        script = (f'"{PYTHON}" scripts/evaluate.py --run "{out}" --sizes 32 128 --loops 6 --limit 32 && '
                  f'"{PYTHON}" scripts/recovery_eval.py --run "{out}" --sizes 32 128 --limit 16')
        evaluations[out] = subprocess.Popen(['bash', '-c', script], cwd=EXPERIMENT_ROOT, env=ENV,
                                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    for out, proc in evaluations.items():
        _, err = proc.communicate()
        if proc.returncode:
            raise RuntimeError(f'{out}\n{err[-3000:]}')
        report['runs'][out.name] = dict(epochs=epochs(out), eval_files=sorted(p.name for p in (out/'eval').iterdir()))
    target = SMOKE/'4L384_A_seed42'
    before = (target/'last.pt').stat().st_mtime
    run(['scripts/train.py', '--stage', 'smoke', '--capacity', '4L384', '--group', 'A', '--seed', '42', '--out', str(target), *LIMITS])
    report['resume_completed_run_is_noop'] = (target/'last.pt').stat().st_mtime == before and len(epochs(target)) == 2
    changed = run(['scripts/train.py', '--stage', 'smoke', '--capacity', '4L384', '--group', 'A', '--seed', '42', '--out', str(target),
                   '--train-limit', '512', '--epochs', '2', '--val-limit', '64'], expect_ok=False)
    report['changed_config_refused'] = changed.returncode != 0 and 'configuration changed' in changed.stderr
    overwrite = run(['scripts/evaluate.py', '--run', str(target), '--sizes', '32', '--loops', '6', '--limit', '32'], expect_ok=False)
    report['eval_overwrite_refused'] = overwrite.returncode != 0 and 'FileExistsError' in overwrite.stderr
    run(['scripts/summarize.py', '--root', str(SMOKE), '--out', str(SMOKE/'summary.json')])
    (EXPERIMENT_ROOT/'reports'/'smoke_results.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'runs'}))
    print('SMOKE_DONE')


if __name__ == '__main__':
    main()
