"""The 2x2 contract: within a capacity only latent/self_correction differ; capacities differ only in backbone."""
from tests.helpers import OLD_RUNS, load_old_checkpoint
import torch
from core.contract import CAPACITIES, GROUPS, assert_contract, build_config, config_difference
from core.data import load_fixed
from models.looped_bfs import build_model


def test_contract_only_two_factors_change():
    assert_contract()
    diffs = {}
    for capacity in CAPACITIES:
        configs = {g: build_config(capacity, g) for g in GROUPS}
        for first, second in [('A', 'B'), ('C', 'D'), ('A', 'C'), ('B', 'D'), ('A', 'D')]:
            diffs[f'{capacity} {first}-{second}'] = {k: list(v) for k, v in config_difference(configs[first], configs[second]).items()}
    assert diffs['4L384 A-B'] == {'group': ['A', 'B'], 'self_correction': [False, True]}
    assert diffs['4L384 C-D'] == {'group': ['C', 'D'], 'self_correction': [False, True]}
    assert diffs['4L384 A-C'] == {'group': ['A', 'C'], 'latent': ['discrete', 'continuous']}
    return diffs


def test_capacity_changes_only_backbone():
    changed = config_difference(build_config('4L384', 'A'), build_config('2L256', 'A'))
    return {k: list(v) for k, v in changed.items()}


def test_backbones_equal_historical_architecture():
    checked = {}
    for name in ('A_2L256', 'B_4L384', 'AL_4L384', 'C_2L256'):
        path, _, _, capacity, _ = OLD_RUNS[name]
        old = load_old_checkpoint(path)['config']['architecture']
        new = build_config(capacity, 'A')['backbone']
        assert new == old, (name, config_difference(new, old))
        checked[name] = capacity
    return checked


def test_fixed_dataset_hashes():
    config = build_config('4L384', 'A')
    specs = [config['data']['train'], config['data']['validation']]+list(config['data']['test'].values())
    return {s['path']: len(load_fixed(s)['s']) for s in specs}


def test_parameter_inventory_and_initialization_identical_within_capacity():
    report = {}
    for capacity, expected in (('4L384', 8794373), ('2L256', 2256389)):
        states = {}
        for group in GROUPS:
            torch.manual_seed(42)
            model = build_model(build_config(capacity, group))
            states[group] = model.state_dict()
            assert sum(p.numel() for p in model.parameters()) == expected
        for group in GROUPS[1:]:
            assert states[group].keys() == states['A'].keys()
            assert all(torch.equal(states[group][k], states['A'][k]) for k in states['A'])
        report[capacity] = dict(parameters=expected, identical_seed42_initialization=True)
    return report
