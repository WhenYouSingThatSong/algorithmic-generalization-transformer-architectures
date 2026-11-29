"""Shared intervention plan, injection exactness, metric bookkeeping on a hand-built case, end-to-end run."""
import numpy as np
import torch
from core_helpers import EXPERIMENT_ROOT, CPU, model_for

from core.data import load_unverified, take
from core.evaluation import evaluate_free_rollout, iterate_rollout
from core.recovery import (CONDITIONS, GRAPH_LEVEL, candidate_mask, make_hook, make_plan, read_trace, recovery_batch,
                           slice_plan, summarize, summarize_injection, concatenate)
from core.state import decode

GRAPHS: int = 2


def load_test_batch(count: int = GRAPHS):
    return take(load_unverified(EXPERIMENT_ROOT / 'data/dfs_data/test_n32.npz'), torch.arange(count), CPU)


def test_plan_is_deterministic_wrong_and_eligible() -> None:
    data = load_test_batch(8)
    first, second = make_plan(data, 77), make_plan(data, 77)
    for condition, fields in CONDITIONS.items():
        entry = first[condition]
        assert torch.equal(entry['step'], second[condition]['step']) and torch.equal(entry['node'], second[condition]['node'])
        for g in range(8):
            step, node = int(entry['step'][g]), int(entry['node'][g])
            trace = read_trace(data, g)
            assert 1 <= step <= 94 and candidate_mask(condition, trace)[step, node]
            for field in fields:
                correct = int(trace[field][step] if field in GRAPH_LEVEL else trace[field][step, node])
                assert int(entry['values'][field][g]) != correct, (condition, field)


def test_hook_injects_exactly_the_planned_cells() -> None:
    data = load_test_batch()
    plan = make_plan(data, 5)
    model, _ = model_for('A')
    model.eval()
    for condition in ('parent', 'stack_top', 'joint', 'finish'):
        entry = slice_plan(plan, condition, 0, GRAPHS)
        hook = make_hook(data, condition, entry, 'teacher', True)
        for g in range(GRAPHS):
            step = int(entry['step'][g])
            states = [s for k, s, _ in iterate_rollout(model, data, step) if k == step]
            injected = decode(hook(step, states[0]).fields)
            for field in CONDITIONS[condition]:
                value = getattr(injected, field)[g]
                cell = value if field in GRAPH_LEVEL else value[int(entry['node'][g])]
                assert int(cell) == int(entry['values'][field][g]), (condition, field)
            teacher_pi = data['pi_h'][g, step].clone()
            if 'pi_h' in CONDITIONS[condition]:
                teacher_pi[int(entry['node'][g])] = int(entry['values']['pi_h'][g])
            assert torch.equal(injected.pi_h[g], teacher_pi)


def test_injection_metrics_on_a_hand_built_trajectory() -> None:
    loops, cells = 6, 4
    clean = torch.ones(loops + 1, 1, cells, dtype=torch.bool)
    dirty = clean.clone()
    dirty[3:5, 0, 0] = False      # target wrong at loops 3,4 then recovered at loop 5
    dirty[3, 0, 1] = False        # propagated error on another cell at loop 3 only
    step = torch.tensor([2])
    base_ok = torch.ones(1, cells, dtype=torch.bool)
    unchanged = torch.tensor([[True, True, False, True]])
    out = summarize_injection(clean, dirty, base_ok, torch.tensor([[0]]), step, unchanged)
    assert int(out['first_recovery']) == 3 and int(out['stable_recovery']) == 3
    assert not bool(out['recovered_1']) and bool(out['recovered_4']) and bool(out['recovered_end'])
    assert int(out['propagated_1']) == 1 and int(out['propagated_2']) == 0
    assert int(out['retained_dirty_1']) == 2 and int(out['retained_clean_1']) == 3
    assert int(out['overcorrect_dirty']) == 1 and int(out['overcorrect_cells']) == 2
    assert int(out['c2i_dirty']) == 1 and int(out['i2c_dirty']) == 2


def test_end_to_end_recovery_is_consistent_with_free_rollout() -> None:
    data = load_test_batch()
    plan = make_plan(data, 9)
    plan['conditions'] = ['parent', 'stack_top']
    model, config = model_for('C')
    model.eval()
    table = concatenate(recovery_batch(model, data, plan, 0))
    rows = summarize(table)
    assert {(r['start'], r['condition']) for r in rows} == {(s, c) for s in ('natural', 'teacher') for c in plan['conditions']}
    teacher = (table['start'] == 'teacher')
    assert table['eligible'][teacher].all()
    natural_exact = evaluate_free_rollout(model, [data], config)['summary']['core_exact']
    clean_natural = table['final_exact_clean'][table['start'] == 'natural']
    assert np.isclose(clean_natural.mean(), natural_exact)
    for row in rows:
        for key in ('recovery_rate_1', 'recovery_rate_end', 'error_propagation_8', 'retention_dirty_8'):
            value = row[key]
            assert value is None or 0. <= value <= 1., (key, value)
