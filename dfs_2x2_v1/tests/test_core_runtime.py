"""Stage guards and exact resume from last.pt at an epoch boundary (CPU)."""
import argparse
import os
import shutil
import uuid
from pathlib import Path

import torch
from core_helpers import EXPERIMENT_ROOT

from core.runtime import APPROVAL_ENV, check_output_dir, resolve_device
from scripts import train

TEST_ROOT: Path = EXPERIMENT_ROOT / 'smoke' / ('_resume_test_' + uuid.uuid4().hex)


def expect(error: type, call) -> None:
    try:
        call()
    except error:
        return
    raise AssertionError(f'expected {error.__name__}')


def test_gpu_requires_matching_approval_and_smoke_is_cpu_only() -> None:
    previous = os.environ.pop(APPROVAL_ENV, None)
    try:
        expect(PermissionError, lambda: resolve_device('cuda', 'smoke'))
        expect(PermissionError, lambda: resolve_device('cuda', 'precheck'))
        os.environ[APPROVAL_ENV] = 'formal'
        expect(PermissionError, lambda: resolve_device('cuda', 'precheck'))
        assert resolve_device('cpu', 'formal').type == 'cpu'
    finally:
        os.environ.pop(APPROVAL_ENV, None)
        if previous is not None:
            os.environ[APPROVAL_ENV] = previous


def test_stages_write_only_under_their_directories() -> None:
    expect(PermissionError, lambda: check_output_dir(EXPERIMENT_ROOT / 'runs/x', 'smoke'))
    expect(PermissionError, lambda: check_output_dir(EXPERIMENT_ROOT.parent / 'bfs_2x2_v1/runs/x', 'formal'))
    check_output_dir(EXPERIMENT_ROOT / 'smoke/x', 'smoke')


def arguments(out: Path, epochs: int) -> argparse.Namespace:
    return argparse.Namespace(capacity='2L256', group='D', seed=7, out=str(out), stage='smoke', device='cpu',
                              memory_fraction=.45, threads=4, train_limit=2, val_limit=2, epochs=epochs,
                              max_updates=None, force_corruption=True, gradient_clip=None, tick_loss=None, bptt_window=None)


def test_resume_from_last_checkpoint_is_exact() -> None:
    shutil.rmtree(TEST_ROOT, ignore_errors=True)
    straight, resumed = TEST_ROOT / 'straight', TEST_ROOT / 'resumed'
    train.main(arguments(straight, 2))
    train.main(arguments(resumed, 1))
    train.main(arguments(resumed, 2))
    first = torch.load(straight / 'last.pt', weights_only=False)
    second = torch.load(resumed / 'last.pt', weights_only=False)
    assert first['global_step'] == second['global_step'] == 2
    assert all(torch.equal(first['model'][k], second['model'][k]) for k in first['model'])
    assert (straight / 'best.pt').exists()
    shutil.rmtree(TEST_ROOT, ignore_errors=True)
