"""Experiment contract: one shared base, two capacities, four groups differing in two factors only."""
import copy
import hashlib
import json
from pathlib import Path
from typing import Any
import yaml

EXPERIMENT_ROOT: Path = Path(__file__).resolve().parents[1]
NEW_ROOT: Path = EXPERIMENT_ROOT.parent
CONFIG_DIR: Path = EXPERIMENT_ROOT/'configs'
GROUPS: tuple[str, ...] = ('A', 'B', 'C', 'D')
CAPACITIES: tuple[str, ...] = ('4L384', '2L256')
FACTOR_KEYS: frozenset[str] = frozenset({'group', 'latent', 'self_correction'})
EXPECTED_FACTORS: dict[str, tuple[str, bool]] = {
    'A': ('discrete', False), 'B': ('discrete', True),
    'C': ('continuous', False), 'D': ('continuous', True)}


def read_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text())


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load_group(group: str) -> dict[str, Any]:
    spec = read_yaml(CONFIG_DIR/'groups'/f'{group}.yaml')
    if set(spec) != FACTOR_KEYS:
        raise ValueError(f'group {group} may only define {sorted(FACTOR_KEYS)}, got {sorted(spec)}')
    if (spec['latent'], spec['self_correction']) != EXPECTED_FACTORS[group] or spec['group'] != group:
        raise ValueError(f'group {group} factors do not match the 2x2 definition')
    return spec


def build_config(capacity: str, group: str) -> dict[str, Any]:
    if capacity not in CAPACITIES:
        raise ValueError(f'unknown capacity {capacity}')
    base = read_yaml(CONFIG_DIR/'train_base.yaml')
    backbone = read_yaml(CONFIG_DIR/f'backbone_{capacity}.yaml')
    config = copy.deepcopy(base)
    config.update(capacity=capacity, backbone=backbone, **load_group(group))
    config['shared_contract_sha256'] = canonical_hash(base)
    config['backbone_sha256'] = canonical_hash(backbone)
    return config


def flatten(value: Any, prefix: str = '') -> dict[str, Any]:
    if not isinstance(value, dict):
        return {prefix: value}
    items: dict[str, Any] = {}
    for key, child in value.items():
        items.update(flatten(child, f'{prefix}.{key}' if prefix else str(key)))
    return items


def config_difference(first: dict[str, Any], second: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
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
