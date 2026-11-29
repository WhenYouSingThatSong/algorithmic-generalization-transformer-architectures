"""Shared recovery plan: deterministic, label-only, guaranteed-invalid targets, identical across groups."""
import json
from tests.helpers import EXPERIMENT_ROOT, fixed_test_batch
import torch
from core.contract import build_config
from core.data import load_fixed, sha256_file
from core.recovery import injection, make_plan
from core.semantics import distances, node_validity
from models.corruption import corrupt_state
from models.looped_bfs import build_model, decode

DATA_DIR = EXPERIMENT_ROOT/'data'


def test_plan_files_match_manifest_and_regenerate():
    manifest = json.loads((DATA_DIR/'recovery_plan_manifest.json').read_text())
    report = {}
    for n in (32, 64, 128):
        entry = manifest[str(n)]
        path = DATA_DIR/entry['path']
        assert sha256_file(path) == entry['sha256']
        saved = torch.load(path, weights_only=False)
        regenerated = make_plan(load_fixed(build_config('4L384', 'A')['data']['test'][n]), entry['seed'])
        assert torch.equal(saved['target'], regenerated['target']) and saved['injection_loop'] == regenerated['injection_loop']
        report[n] = dict(graphs=entry['graphs'], injection_loop=entry['injection_loop'], depth_histogram=entry['target_depth_histogram'])
    return report


def test_injection_is_invalid_and_identical_for_every_group():
    b = fixed_test_batch(32, 16)
    plan = torch.load(DATA_DIR/'recovery_plan_n32.pt', weights_only=False)
    target = plan['target'][:16]
    dist = distances(b['adj'], b['s'])
    assert (dist[torch.arange(16), target] > 0).all()
    teacher_state = (torch.nn.functional.one_hot(b['out'], 32).float(), b['final_reach'], torch.zeros(16, 32, 1))
    decoded = {}
    for condition in ('parent', 'reach', 'both'):
        mask, pointer_target, reach_target = injection(b, teacher_state, target, condition)
        for group in 'ABCD':
            torch.manual_seed(0)
            model = build_model(build_config('2L256', group))
            soft = (model.initial(b)[0]*.3+teacher_state[0]*.7, teacher_state[1]*.8+.1, teacher_state[2])
            base = teacher_state if group in 'AB' else soft
            corrupted = corrupt_state(base, mask, pointer_target, reach_target, 'swap')
            valid = node_validity(*decode(corrupted), b['adj'], dist)
            assert not valid[mask].any(), (condition, group)
            assert torch.equal(valid[~mask], node_validity(*decode(base), b['adj'], dist)[~mask])
            decoded[(condition, group)] = tuple(x[mask] for x in decode(corrupted))
        for group in 'BCD':
            assert all(torch.equal(x, y) for x, y in zip(decoded[(condition, 'A')], decoded[(condition, group)]))
    return 'target node invalid after every condition; decoded injected fields identical for A/B/C/D'
