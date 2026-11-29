"""Config consistency: DFS base derived from the live BFS YAML; groups differ only in the two factors."""
import json

from core_helpers import EXPERIMENT_ROOT

from core.contract import (BFS_BASE_PATH, BFS_ROOT, CAPACITIES, GROUPS, INHERITED_FROM_BFS, assert_contract, build_config,
                           config_difference, read_dotted, read_yaml)
from scripts.derive_config import build_dfs_base


def test_contract_holds_for_all_groups_and_capacities() -> None:
    assert_contract()


def test_inherited_settings_equal_live_bfs_yaml() -> None:
    bfs = read_yaml(BFS_BASE_PATH)
    config = build_config('2L256', 'A')
    for key in INHERITED_FROM_BFS:
        assert read_dotted(config, key) == read_dotted(bfs, key), key
    assert config['optimization']['gradient_clip'] == 1.0 and config['selection'] == 'last_epoch'
    assert config['rollout']['bptt_window'] == 8
    assert config['loss']['ticks'] == config['loss']['time'] == 'mse_over_2n_squared'


def test_backbones_are_byte_copies_of_bfs() -> None:
    for capacity in CAPACITIES:
        ours = (EXPERIMENT_ROOT / f'configs/backbone_{capacity}.yaml').read_bytes()
        assert ours == (BFS_ROOT / f'configs/backbone_{capacity}.yaml').read_bytes()


def test_committed_base_equals_fresh_derivation_and_diff_report() -> None:
    bfs = read_yaml(BFS_BASE_PATH)
    assert read_yaml(EXPERIMENT_ROOT / 'configs/train_base.yaml') == build_dfs_base(bfs)
    report = json.loads((EXPERIMENT_ROOT / 'reports/config_diff_vs_bfs.json').read_text())
    difference = config_difference(bfs, build_dfs_base(bfs))
    assert set(report['difference']) == set(difference)
    assert {k for k in difference if k.startswith('optimization.') or k == 'seeds'} == {'optimization.gradient_clip'}
    assert difference['optimization.gradient_clip'] == ('none', 1.0)


def test_group_files_only_set_factors() -> None:
    for group in GROUPS:
        spec = read_yaml(EXPERIMENT_ROOT / f'configs/groups/{group}.yaml')
        assert set(spec) == {'group', 'latent', 'self_correction'}
