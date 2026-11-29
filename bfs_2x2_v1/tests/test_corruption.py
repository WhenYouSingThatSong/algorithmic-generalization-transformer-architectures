"""B and D must receive semantically identical corruption; A and C must never be corrupted."""
from collections import defaultdict
from tests.helpers import fixed_test_batch, train_batch
import torch
import torch.nn.functional as F
from core.contract import build_config
from models.corruption import (BatchPlan, CorruptionSchedule, candidates, corrupt_state, draw_batch_plan,
                               plan_generator, step_mask, swap_rows, teacher)
from models.looped_bfs import build_model
from models.rollout import rollout_loss, rollout_steps, step_losses, teacher_state

SCHEDULE = CorruptionSchedule.from_config(build_config('4L384', 'A'))
SEMANTIC_KEYS = ('masked_nodes', 'parent_error_vs_teacher', 'reach_error_vs_teacher', 'any_error_vs_teacher', 'decoded_equals_target')


def forced(plan: BatchPlan) -> BatchPlan:
    return BatchPlan(True, plan.token, plan.pointer_target, plan.reach_target)


def group_models(capacity: str = '2L256') -> dict:
    out = {}
    for group in 'ABCD':
        torch.manual_seed(0)
        out[group] = build_model(build_config(capacity, group)).eval()
    return out


def test_plan_stream_independent_of_group_and_coin():
    first = plan_generator(42, SCHEDULE)
    second = plan_generator(42, SCHEDULE)
    plans_a = [draw_batch_plan(first, 3, 32, 32, SCHEDULE) for _ in range(200)]
    plans_b = [draw_batch_plan(second, 3, 32, 32, SCHEDULE) for _ in range(200)]
    assert all(torch.equal(x.token, y.token) and torch.equal(x.pointer_target, y.pointer_target) and x.apply == y.apply
               for x, y in zip(plans_a, plans_b))
    return dict(coin_rate_200_batches=sum(p.apply for p in plans_a)/200)


def test_swap_is_permutation_and_equals_onehot_on_hard_rows():
    generator = torch.Generator().manual_seed(1)
    soft = torch.rand(4, 32, 32, generator=generator).softmax(-1)
    target = torch.randint(32, (4, 32), generator=generator)
    swapped = swap_rows(soft, target)
    assert torch.equal(swapped.sort(-1).values, soft.sort(-1).values), 'swap must preserve row values (entropy)'
    assert torch.equal(swapped.argmax(-1), target)
    hard = F.one_hot(soft.argmax(-1), 32).float()
    assert torch.equal(swap_rows(hard, target), F.one_hot(target, 32).float())
    mask = torch.ones(4, 32, dtype=torch.bool)
    reach = torch.rand(4, 32, generator=generator)
    bits = torch.randint(2, (4, 32), generator=generator)
    _, new_reach, _ = corrupt_state((soft, reach, torch.zeros(4, 32, 1)), mask, target, bits)
    assert torch.equal(new_reach > .5, bits.bool())
    return 'swap preserves sorted row values; equals one-hot replacement on hard rows; reach decodes to target bit'


def test_A_and_C_never_corrupted_and_otherwise_identical_to_B_and_D():
    b = train_batch(32)
    plan = forced(draw_batch_plan(plan_generator(7, SCHEDULE), rollout_steps(b), 32, 32, SCHEDULE))
    off = BatchPlan(False, plan.token, plan.pointer_target, plan.reach_target)
    m = group_models()
    report = {}
    for clean, sc in (('A', 'B'), ('C', 'D')):
        m[sc].load_state_dict(m[clean].state_dict())
        loss_clean, rec_clean = rollout_loss(m[clean], b, plan, build_config('2L256', clean))
        loss_off, _ = rollout_loss(m[sc], b, off, build_config('2L256', sc))
        loss_on, rec_on = rollout_loss(m[sc], b, plan, build_config('2L256', sc))
        assert 'masked_nodes' not in rec_clean
        assert torch.equal(loss_clean, loss_off), 'with corruption off the SC group must equal its clean partner exactly'
        assert rec_on['masked_nodes'] > 0 and not torch.equal(loss_clean, loss_on)
        report[f'{clean}/{sc}'] = dict(loss_clean=float(loss_clean), loss_sc_corrupted=float(loss_on), masked=rec_on['masked_nodes'])
    return report


def test_B_and_D_semantic_match_same_graph_node_time_target():
    m = group_models()
    report = defaultdict(int)
    generator = plan_generator(42, SCHEDULE)
    for offset in range(0, 512, 32):
        b = train_batch(32, offset)
        plan = forced(draw_batch_plan(generator, rollout_steps(b), 32, 32, SCHEDULE))
        _, rec_b = rollout_loss(m['B'], b, plan, build_config('2L256', 'B'))
        _, rec_d = rollout_loss(m['D'], b, plan, build_config('2L256', 'D'))
        for key in SEMANTIC_KEYS:
            assert rec_b[key] == rec_d[key], key
            report[key] += rec_b[key]
        assert rec_b['decoded_equals_target'] == rec_b['masked_nodes'] and rec_b['unmasked_changed'] == rec_d['unmasked_changed'] == 0
        for t in range(rollout_steps(b)):
            assert torch.equal(step_mask(b, plan, t, True), candidates(b, t) & plan.token[t])
        report['parent_changed_vs_model_B'] += rec_b['parent_changed_vs_model']
        report['parent_changed_vs_model_D'] += rec_d['parent_changed_vs_model']
    masked = report['masked_nodes']
    return dict(**report, parent_error_rate=report['parent_error_vs_teacher']/masked,
                reach_error_rate=report['reach_error_vs_teacher']/masked, any_error_rate=report['any_error_vs_teacher']/masked,
                expected_parent_error_rate=31/32, expected_reach_error_rate=.5)


def test_mask_is_identical_per_node_and_time_between_B_and_D():
    b = train_batch(32, 64)
    plan = forced(draw_batch_plan(plan_generator(3, SCHEDULE), rollout_steps(b), 32, 32, SCHEDULE))
    m = group_models()
    decoded = {}
    for group in 'BD':
        state = m[group].initial(b)
        per_step = []
        for t in range(rollout_steps(b)):
            mask = step_mask(b, plan, t, True)
            state = corrupt_state(state, mask, plan.pointer_target[t], plan.reach_target[t])
            per_step.append((mask, state[0].argmax(-1)[mask], (state[1] > .5)[mask]))
            with torch.no_grad():
                state = m[group].feedback(*m[group].step(b, state))
        decoded[group] = per_step
    for (mb, pb, rb), (md, pd, rd) in zip(decoded['B'], decoded['D']):
        assert torch.equal(mb, md) and torch.equal(pb, pd) and torch.equal(rb, rd)
    return dict(steps=len(decoded['B']), masked_per_step=[int(x[0].sum()) for x in decoded['B']])


def test_corrupted_entries_are_detached_and_unmasked_untouched():
    parent = torch.rand(2, 8, 8).softmax(-1).requires_grad_()
    reach = torch.rand(2, 8).requires_grad_()
    mask = torch.zeros(2, 8, dtype=torch.bool)
    mask[:, :3] = True
    new_parent, new_reach, _ = corrupt_state((parent, reach, torch.zeros(2, 8, 1)), mask, torch.randint(8, (2, 8)), torch.randint(2, (2, 8)))
    (new_parent.sum()+new_reach.sum()).backward()
    assert parent.grad[mask].abs().sum() == 0 and reach.grad[mask].abs().sum() == 0
    assert parent.grad[~mask].abs().sum() > 0 and torch.equal(new_parent[~mask], parent[~mask].detach())
    return 'masked rows receive no gradient; unmasked rows unchanged'


def test_recovery_target_is_teacher_next_state():
    b = train_batch(32, 96)
    plan = forced(draw_batch_plan(plan_generator(11, SCHEDULE), rollout_steps(b), 32, 32, SCHEDULE))
    model = group_models()['D']
    config = build_config('2L256', 'D')
    _, record = rollout_loss(model, b, plan, config)
    state, expected_ce, expected_bce, expected_recovered = model.initial(b), 0., 0., 0
    with torch.no_grad():
        for t in range(rollout_steps(b)):
            mask = step_mask(b, plan, t, True)
            state = corrupt_state(state, mask, plan.pointer_target[t], plan.reach_target[t])
            pl, rl, z = model.step(b, state)
            target_parent, target_reach = teacher(b, t+1)
            pointer, reach = step_losses(pl, rl, target_parent, target_reach)
            expected_ce += float(pointer[mask].sum())
            expected_bce += float(reach[mask].sum())
            expected_recovered += int(((pl.argmax(-1) == target_parent) & ((rl > 0) == (target_reach > .5)))[mask].sum())
            state = model.feedback(pl, rl, z)
    assert abs(record['recovery_pointer_ce_sum']-expected_ce) < 1e-3 and abs(record['recovery_reach_bce_sum']-expected_bce) < 1e-3
    assert record['one_step_recovered'] == expected_recovered
    return dict(masked=record['masked_nodes'], recovery_pointer_ce_per_node=expected_ce/record['masked_nodes'])


def test_padding_does_not_affect_loss():
    b = fixed_test_batch(32, 32)
    changed = {k: v.clone() for k, v in b.items()}
    for j, h in enumerate(b['lengths'].tolist()):
        changed['pi'][h:, j] = 31
        changed['reach'][h:, j] = 1
    plan = forced(draw_batch_plan(plan_generator(5, SCHEDULE), rollout_steps(b), 32, 32, SCHEDULE))
    report = {}
    for group, model in group_models().items():
        config = build_config('2L256', group)
        first, _ = rollout_loss(model, b, plan, config)
        second, _ = rollout_loss(model, changed, plan, config)
        assert torch.equal(first, second)
        report[group] = float(first)
    return report


def test_teacher_state_helper_matches_hint():
    b = fixed_test_batch(32, 4)
    parent, reach, _ = teacher_state(b, 1, torch.zeros(4, 32, 1))
    assert torch.equal(parent.argmax(-1), teacher(b, 1)[0])
    return 'ok'
