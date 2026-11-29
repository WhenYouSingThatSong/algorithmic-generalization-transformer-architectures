"""Experiment contract: shared DFS base derived from the BFS 2x2 YAML, two capacities, four groups.

Keys in INHERITED_FROM_BFS must stay equal to the live BFS 2x2 YAML; group files may only set
`group`, `latent` and `self_correction`.
"""
import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import yaml

from core import EXPERIMENT_ROOT, REPO_ROOT

CONFIG_DIR: Path = EXPERIMENT_ROOT / 'configs'
BFS_ROOT: Path = REPO_ROOT / 'bfs_2x2_v1'
BFS_BASE_PATH: Path = BFS_ROOT / 'configs/train_base.yaml'
GROUPS: Tuple[str, ...] = ('A', 'B', 'C', 'D')
CAPACITIES: Tuple[str, ...] = ('4L384', '2L256')
FACTOR_KEYS: frozenset = frozenset({'group', 'latent', 'self_correction'})
EXPECTED_FACTORS: Dict[str, Tuple[str, bool]] = {
    'A': ('discrete', False), 'B': ('discrete', True),
    'C': ('continuous', False), 'D': ('continuous', True)}
INHERITED_FROM_BFS: Tuple[str, ...] = (
    'seeds', 'optimization.optimizer', 'optimization.lr', 'optimization.betas', 'optimization.eps',
    'optimization.weight_decay', 'optimization.scheduler', 'optimization.batch_size', 'optimization.epochs',
    'optimization.updates_per_epoch', 'optimization.total_updates', 'optimization.shuffle', 'optimization.precision',
    'optimization.matmul_precision', 'rollout.mode', 'rollout.discrete_feedback', 'loss.reduction', 'loss.target',
    'loss.extra_terms', 'corruption.batch_prob', 'corruption.token_prob', 'corruption.apply_to',
    'corruption.corrupted_entries', 'corruption.plan_generator_seed_offset', 'validation.every_epochs',
    'evaluation.sizes', 'evaluation.batch_size', 'selection')


def read_yaml(path: Path) -> Dict[str, Any]:
    return yaml.safe_load(path.read_text())


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_dotted(config: Dict[str, Any], dotted: str) -> Any:
    value: Any = config
    for part in dotted.split('.'):
        value = value[part]
    return value


def check_inherited(dfs_base: Dict[str, Any], bfs_base: Dict[str, Any]) -> None:
    drifted = [k for k in INHERITED_FROM_BFS if read_dotted(dfs_base, k) != read_dotted(bfs_base, k)]
    if drifted:
        raise ValueError(f'DFS base drifted from BFS 2x2 YAML on {drifted}; rerun scripts/derive_config.py')


def load_group(group: str) -> Dict[str, Any]:
    spec: Dict[str, Any] = read_yaml(CONFIG_DIR / 'groups' / f'{group}.yaml')
    if set(spec) != FACTOR_KEYS:
        raise ValueError(f'group {group} may only define {sorted(FACTOR_KEYS)}, got {sorted(spec)}')
    if (spec['latent'], spec['self_correction']) != EXPECTED_FACTORS[group] or spec['group'] != group:
        raise ValueError(f'group {group} factors do not match the 2x2 definition')
    return spec


def build_config(capacity: str, group: str) -> Dict[str, Any]:
    if capacity not in CAPACITIES:
        raise ValueError(f'unknown capacity {capacity}')
    base: Dict[str, Any] = read_yaml(CONFIG_DIR / 'train_base.yaml')
    check_inherited(base, read_yaml(BFS_BASE_PATH))
    backbone: Dict[str, Any] = read_yaml(CONFIG_DIR / f'backbone_{capacity}.yaml')
    config: Dict[str, Any] = copy.deepcopy(base)
    config.update(capacity=capacity, backbone=backbone, **load_group(group))
    config['shared_contract_sha256'] = canonical_hash(base)
    config['backbone_sha256'] = canonical_hash(backbone)
    return config


def flatten(value: Any, prefix: str = '') -> Dict[str, Any]:
    if not isinstance(value, dict):
        return {prefix: value}
    items: Dict[str, Any] = {}
    for key, child in value.items():
        items.update(flatten(child, f'{prefix}.{key}' if prefix else str(key)))
    return items


def config_difference(first: Dict[str, Any], second: Dict[str, Any]) -> Dict[str, Tuple[Any, Any]]:
    left, right = flatten(first), flatten(second)
    return {k: (left.get(k), right.get(k)) for k in sorted(set(left) | set(right)) if left.get(k) != right.get(k)}


def assert_contract() -> None:
    for capacity in CAPACITIES:
        configs = {g: build_config(capacity, g) for g in GROUPS}
        for first in GROUPS:
            for second in GROUPS:
                changed = set(config_difference(configs[first], configs[second]))
                if not changed <= FACTOR_KEYS:
                    raise AssertionError(f'{capacity} {first} vs {second} differ outside factors: {sorted(changed - FACTOR_KEYS)}')
    for group in GROUPS:
        changed = set(config_difference(build_config('4L384', group), build_config('2L256', group)))
        allowed = {k for k in changed if k.startswith('backbone.') or k in ('capacity', 'backbone_sha256')}
        if changed != allowed:
            raise AssertionError(f'capacity change for {group} touched {sorted(changed - allowed)}')
