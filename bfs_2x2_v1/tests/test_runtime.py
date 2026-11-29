"""GPU stage and output-directory guards; never launches training."""
import os
import subprocess
import sys
from tests.helpers import EXPERIMENT_ROOT
from core.runtime import APPROVAL_ENV, STAGE_DIRS, check_output_dir, resolve_device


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


def test_formal_train_needs_approval():
    env = {k: v for k, v in os.environ.items() if k != APPROVAL_ENV}
    train = subprocess.run([sys.executable, str(EXPERIMENT_ROOT/'scripts/train.py'), '--stage', 'formal', '--capacity', '2L256',
                            '--group', 'A', '--seed', '1', '--out', str(STAGE_DIRS['formal']/'should_not_exist'), '--device', 'cuda'],
                           env=env, capture_output=True, text=True)
    assert train.returncode != 0 and 'PermissionError' in train.stderr
    assert not (STAGE_DIRS['formal']/'should_not_exist').exists()
    return 'formal train refuses to start without approval'
