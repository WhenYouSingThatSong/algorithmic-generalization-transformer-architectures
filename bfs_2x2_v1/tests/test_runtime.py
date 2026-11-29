"""GPU approval guard, output directory guard, and queue job lists (dry run only)."""
import os
import subprocess
import sys
from tests.helpers import EXPERIMENT_ROOT
from core.runtime import APPROVAL_ENV, STAGE_DIRS, check_output_dir, resolve_device
from scripts.gpu_queue import jobs


def raises(fn, *args) -> bool:
    try:
        fn(*args)
    except PermissionError:
        return True
    return False


def test_gpu_requires_matching_approval():
    os.environ.pop(APPROVAL_ENV, None)
    assert raises(resolve_device, 'cuda', 'smoke')
    assert raises(resolve_device, 'cuda', 'precheck')
    assert raises(resolve_device, 'cuda', 'formal')
    os.environ[APPROVAL_ENV] = 'precheck'
    try:
        assert raises(resolve_device, 'cuda', 'formal')
        assert raises(resolve_device, 'cuda', 'smoke')
    finally:
        os.environ.pop(APPROVAL_ENV)
    assert resolve_device('cpu', 'smoke').type == 'cpu'
    return 'cuda refused without exact approval; smoke is CPU-only'


def test_output_dirs_are_stage_scoped():
    assert raises(check_output_dir, EXPERIMENT_ROOT/'runs/x', 'smoke')
    assert raises(check_output_dir, EXPERIMENT_ROOT.parent/'runs/bfs_paper_aligned_v1/A_seed42', 'formal')
    check_output_dir(STAGE_DIRS['smoke']/'x', 'smoke')
    return {k: str(v) for k, v in STAGE_DIRS.items()}


def test_queue_job_lists():
    precheck, formal = jobs('precheck'), jobs('formal')
    assert len(precheck) == 8 and len(formal) == 24
    assert len({(j['capacity'], j['group'], j['seed']) for j in formal}) == 24
    return dict(precheck=len(precheck), formal=len(formal))


def test_formal_rejects_contract_overrides_and_queue_needs_approval():
    env = {k: v for k, v in os.environ.items() if k != APPROVAL_ENV}
    train = subprocess.run([sys.executable, str(EXPERIMENT_ROOT/'scripts/train.py'), '--stage', 'formal', '--capacity', '2L256',
                            '--group', 'A', '--seed', '1', '--out', str(STAGE_DIRS['formal']/'should_not_exist'), '--device', 'cuda'],
                           env=env, capture_output=True, text=True)
    queue = subprocess.run([sys.executable, str(EXPERIMENT_ROOT/'scripts/gpu_queue.py'), '--stage', 'formal'],
                           env=env, capture_output=True, text=True)
    assert train.returncode != 0 and 'PermissionError' in train.stderr
    assert queue.returncode != 0 and 'PermissionError' in queue.stderr
    assert not (STAGE_DIRS['formal']/'should_not_exist').exists()
    return 'formal train and queue refuse to start without approval'
