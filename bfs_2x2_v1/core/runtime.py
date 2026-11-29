"""Stage guard: smoke runs are CPU-only; GPU stages need an explicit, matching approval variable."""
import hashlib
import os
from pathlib import Path
import torch
from core.contract import EXPERIMENT_ROOT

APPROVAL_ENV: str = 'BFS2X2_GPU_APPROVAL'
STAGES: tuple[str, ...] = ('smoke', 'precheck', 'formal')
STAGE_DIRS: dict[str, Path] = {'smoke': EXPERIMENT_ROOT/'smoke', 'precheck': EXPERIMENT_ROOT/'precheck', 'formal': EXPERIMENT_ROOT/'runs'}
SOURCE_FILES: tuple[str, ...] = ('core/contract.py', 'core/data.py', 'core/semantics.py', 'core/evaluation.py', 'core/recovery.py',
                                 'core/runtime.py', 'models/looped_bfs.py', 'models/corruption.py', 'models/rollout.py',
                                 'scripts/train.py', 'configs/train_base.yaml')


def resolve_device(requested: str, stage: str) -> torch.device:
    if stage not in STAGES:
        raise ValueError(f'unknown stage {stage}')
    if requested.startswith('cuda'):
        if stage == 'smoke':
            raise PermissionError('smoke stage is CPU-only')
        if os.environ.get(APPROVAL_ENV) != stage:
            raise PermissionError(f'GPU use for stage {stage} requires {APPROVAL_ENV}={stage}')
    return torch.device(requested)


def check_output_dir(out: Path, stage: str) -> None:
    root = STAGE_DIRS[stage].resolve()
    if root not in out.resolve().parents:
        raise PermissionError(f'stage {stage} must write under {root}, got {out}')


def source_hashes() -> dict[str, str]:
    return {name: hashlib.sha256((EXPERIMENT_ROOT/name).read_bytes()).hexdigest() for name in SOURCE_FILES}
