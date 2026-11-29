"""Continue the current DFS protocol in a separate formal run family.

Select any idle GPU; use one GPU at a time, without external compute processes.
Keep the frozen 24-run / 100-epoch budget and stop on failed prerequisites.
"""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

REPO = Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/algorithmic-generalization-transformer-architectures')
ROOT = REPO / 'dfs_2x2_v1'
REPORT = ROOT / 'reports/continue_20261127'
RUNS = ROOT / 'runs/stable_20261127'
PYTHON = '/data/cuiyuehan/conda/envs/clrs-new/bin/python'
GPU = '1'
UUID = 'GPU-7151b14c-0e53-9c27-f821-3732aa48c48d'


def emit(event, **fields):
    print(json.dumps(dict(time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), event=event, **fields)), flush=True)


def find_idle_gpu(required_mib):
    try:
        rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free,utilization.gpu', '--format=csv,noheader,nounits'], text=True, timeout=15)
        apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True, timeout=15)
        occupied = {line.split(',')[0].strip() for line in apps.splitlines() if line.strip()}
        candidates = []
        for row in rows.splitlines():
            index, uuid, free, util = [part.strip() for part in row.split(',')]
            if uuid not in occupied and int(free) >= required_mib and int(util) < 50:
                candidates.append((int(free), int(index), uuid))
        if candidates:
            _, index, uuid = max(candidates)
            return str(index), uuid
    except (subprocess.SubprocessError, ValueError, OSError) as exc:
        emit('gpu_probe_retry', error=str(exc))
    return None


def main():
    global GPU, UUID
    REPORT.mkdir(parents=True, exist_ok=True)
    lock = open(REPORT / 'queue.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (REPORT / 'queue.pid').write_text(str(os.getpid()))
    gates = json.loads((REPORT / 'verified_tests.json').read_text())
    if gates['failed'] or gates['passed'] < 60:
        raise RuntimeError('The complete current DFS test suite must pass before launch')
    sys.path.insert(0, str(ROOT))
    from core.contract import assert_contract, build_config
    from core.runtime import source_hashes
    assert_contract()
    hashes = source_hashes()
    manifest_path = REPORT / 'training_source_hashes.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != hashes:
        raise RuntimeError('Training source changed since this queue was created')
    manifest_path.write_text(json.dumps(hashes, indent=2))
    jobs = [(cap, group, seed) for cap in ('2L256', '4L384') for seed in (42, 1234, 2025) for group in 'ABCD']
    RUNS.mkdir(parents=True, exist_ok=True)
    pending = []
    for cap, group, seed in jobs:
        out = RUNS / f'{cap}_{group}_seed{seed}'
        if (out / 'DONE').exists():
            if (out / 'DONE').read_text().strip() != '100 epochs, 156300 updates':
                raise RuntimeError(f'Unexpected completion marker: {out}')
        else:
            pending.append((cap, group, seed, out))
    env = os.environ.copy()
    # Training uses frozen NPZ data, without importing the CLRS/JAX/TF stack.
    env.pop('PYTHONPATH', None)
    env.update(CUDA_VISIBLE_DEVICES=GPU, DFS2X2_GPU_APPROVAL='formal', JAX_PLATFORMS='cpu',
               OMP_NUM_THREADS='2', PYTHONUNBUFFERED='1')
    running = {}
    failed = False
    heartbeat = 0
    emit('queue_started', total=24, pending=len(pending), gpu_policy='any_idle_gpu_one_at_a_time', run_root=str(RUNS), protocol=build_config('2L256', 'A')['shared_contract_sha256'])
    while pending or running:
        for pid, (proc, job, log) in list(running.items()):
            code = proc.poll()
            if code is None:
                continue
            log.close()
            del running[pid]
            cap, group, seed, out = job
            complete = code == 0 and (out / 'DONE').exists() and (out / 'DONE').read_text().strip() == '100 epochs, 156300 updates'
            emit('finished' if complete else 'failed', pid=pid, code=code, run=out.name)
            if not complete:
                (out / 'FAILED').write_text(str(code))
                failed = True
        if failed:
            pending.clear()  # Other already-running jobs may finish; do not start new work.
        if pending:
            cap, group, seed, out = pending[0]
            if not running:
                selected = find_idle_gpu(20000 if cap == '2L256' else 40000)
                if selected is None:
                    if time.time() - heartbeat > 300:
                        emit('waiting_for_idle_gpu', pending=len(pending), running={}, scanned='all GPUs', failed=False)
                        heartbeat = time.time()
                    time.sleep(20)
                    continue
                GPU, UUID = selected
                env['CUDA_VISIBLE_DEVICES'] = UUID
                emit('selected_idle_gpu', gpu=GPU, uuid=UUID)
            limit = 4 if cap == '2L256' else 2
            same_capacity = all(job[0] == cap for _, job, _ in running.values())
            if len(running) < limit and same_capacity:
                row = subprocess.check_output(['nvidia-smi', '-i', UUID, '--query-gpu=memory.free,utilization.gpu', '--format=csv,noheader,nounits'], text=True, timeout=15).strip()
                free, util = map(int, row.split(','))
                apps = subprocess.check_output(['nvidia-smi', '-i', UUID, '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True, timeout=15)
                pids = {int(line.strip()) for line in apps.splitlines() if line.strip().isdigit()}
                external = pids - set(running)
                threshold = 20000 if cap == '2L256' else 40000
                disk_free = shutil.disk_usage(RUNS).free
                if not external and free >= threshold and (running or util < 50) and disk_free >= 3 * 1024**3:
                    if source_hashes() != hashes:
                        raise RuntimeError('Training code changed; refusing to mix versions across runs')
                    pending.pop(0)
                    out.mkdir(parents=True, exist_ok=True)
                    cmd = [PYTHON, '-u', str(ROOT / 'scripts/train.py'), '--stage', 'formal', '--device', 'cuda',
                           '--memory-fraction', '.25' if cap == '2L256' else '.5', '--capacity', cap,
                           '--group', group, '--seed', str(seed), '--out', str(out)]
                    (out / 'launch.json').write_text(json.dumps(dict(command=cmd, gpu=GPU, started_at=time.time()), indent=2))
                    log = open(out / 'console.log', 'a')
                    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                    running[proc.pid] = (proc, (cap, group, seed, out), log)
                    emit('started', pid=proc.pid, gpu=GPU, run=out.name, free_mib=free, disk_free_bytes=disk_free)
        if time.time() - heartbeat > 300:
            emit('heartbeat', running={pid: job[3].name for pid, (_, job, _) in running.items()}, pending=len(pending), failed=failed)
            heartbeat = time.time()
        if pending or running:
            time.sleep(20)
    emit('queue_failed' if failed else 'queue_finished')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
