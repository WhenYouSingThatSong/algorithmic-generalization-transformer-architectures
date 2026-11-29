"""Wait for the already-started CPU gates, then run the detached DFS queue."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/algorithmic-generalization-transformer-architectures/dfs_2x2_v1')
REPORT = ROOT / 'reports/continue_20261127'


def main():
    pid = int(sys.argv[1])
    # A report older than this launch cannot satisfy the gates.
    minimum_mtime = float(sys.argv[2])
    print(json.dumps(dict(event='waiting_for_tests', pid=pid, time=time.time())), flush=True)
    original = None
    proc = Path('/proc') / str(pid) / 'stat'
    if proc.exists():
        original = proc.read_text().split()[21]
    while proc.exists():
        fields = proc.read_text().split()
        if fields[2] == 'Z' or fields[21] != original:
            break
        time.sleep(20)
    result = ROOT / 'reports/test_results.json'
    if result.stat().st_mtime < minimum_mtime:
        raise RuntimeError('Test process exited without writing a fresh complete report; see continue_tests_20261127.log')
    gates = json.loads(result.read_text())
    if gates['failed'] or gates['passed'] < 60:
        raise RuntimeError(f'Test gate failed: {gates["passed"]} passed, {gates["failed"]} failed')
    REPORT.mkdir(exist_ok=True)
    (REPORT / 'verified_tests.json').write_text(json.dumps(gates, indent=2))
    print(json.dumps(dict(event='gates_passed', passed=gates['passed'], time=time.time())), flush=True)
    with open(REPORT / 'queue.log', 'a') as log:
        env = os.environ.copy()
        env.pop('PYTHONPATH', None)
        code = subprocess.call([sys.executable, '-u', str(REPORT / 'continue_queue.py')],
                               cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
