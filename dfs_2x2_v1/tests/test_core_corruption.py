"""Shared corruption plan, B/D matching, A/C exclusion, operator exactness and persistence in free running."""
import torch
from core_helpers import model_for, small_batch, truncate

from core.corruption import (CORRUPTIBLE, CorruptionSchedule, candidates, corrupt_state, draw_batch_plan, map_targets,
                             plan_generator, step_masks)
from core.evaluation import iterate_rollout
from core.rollout import rollout_loss
from core.state import LoopState, decode, encode, feedback, initial_state, teacher_fields
from dfs_looped_model import prepare_graph

SCHEDULE = CorruptionSchedule(batch_prob=0.05, token_prob=0.5, seed_offset=1000003)


def test_plan_stream_does_not_depend_on_coin() -> None:
    always, never = CorruptionSchedule(1.0, 0.5, 7), CorruptionSchedule(0.0, 0.5, 7)
    first, second = plan_generator(42, always), plan_generator(42, never)
    for _ in range(3):
        a, b = draw_batch_plan(first, 9, 4, 32, always), draw_batch_plan(second, 9, 4, 32, never)
        assert a.apply and not b.apply
        assert all(torch.equal(a.token[k], b.token[k]) and torch.equal(a.uniform[k], b.uniform[k]) for k in CORRUPTIBLE)
    assert torch.equal(first.get_state(), second.get_state())


def test_candidates_are_cells_written_in_teacher_hint() -> None:
    batch = small_batch(2)
    assert not any(bool(m.any()) for m in candidates(batch, 0).values())
    for step in (1, 2, 3, 40, 94):
        now, before = teacher_fields(batch, step), teacher_fields(batch, step - 1)
        for name, mask in candidates(batch, step).items():
            assert torch.equal(mask, getattr(now, name) != getattr(before, name))


def test_targets_stay_in_field_domains() -> None:
    batch = small_batch(2)
    plan = draw_batch_plan(plan_generator(1, SCHEDULE), 95, 2, 32, SCHEDULE, force_apply=True)
    for step in (1, 30, 94):
        targets, time_now = map_targets(batch, plan, step), teacher_fields(batch, step).time
        assert all(int(targets[k].max()) < 32 and int(targets[k].min()) >= 0 for k in ('pi_h', 's_prev', 's', 'u', 's_last'))
        assert int(targets['color'].max()) < 3
        assert bool((targets['d'] <= time_now[:, None]).all()) and bool((targets['f'] <= time_now[:, None]).all())
        assert int(targets['time'].max()) <= 64


def random_state(group: str, batch):
    model, _ = model_for(group)
    model.eval()
    graph = prepare_graph(batch['A'], batch['pos'])
    with torch.no_grad():
        logits, latent = model.step(encode(model, initial_state(model, batch), graph), graph)
    return model, feedback(model, logits, latent)


def full_masks(batch, step: int):
    masks = candidates(batch, step)
    return {k: v | (torch.rand(v.shape, generator=torch.Generator().manual_seed(3)) < .3) for k, v in masks.items()}


def test_discrete_operator_writes_exact_one_hot_targets_only() -> None:
    batch = small_batch(2)
    _, state = random_state('B', batch)
    plan = draw_batch_plan(plan_generator(2, SCHEDULE), 95, 2, 32, SCHEDULE, force_apply=True)
    masks, targets = full_masks(batch, 5), map_targets(batch, plan, 5)
    corrupted = corrupt_state(state, masks, targets)
    decoded, before = decode(corrupted.fields), decode(state.fields)
    for name in CORRUPTIBLE:
        expected = torch.where(masks[name], targets[name].to(getattr(before, name).dtype), getattr(before, name))
        assert torch.equal(getattr(decoded, name), expected), name
    pointer = corrupted.fields.pointers['pi_h']
    assert torch.equal(pointer, torch.nn.functional.one_hot(pointer.argmax(-1), 32).float())
    assert torch.equal(corrupted.fields.ticks['d'], corrupted.fields.ticks['d'].round())
    untouched = ~masks['color']
    assert torch.equal(corrupted.fields.color[untouched], state.fields.color[untouched])


def test_continuous_operator_preserves_row_shape_and_residual() -> None:
    batch = small_batch(2)
    _, state = random_state('D', batch)
    plan = draw_batch_plan(plan_generator(3, SCHEDULE), 95, 2, 32, SCHEDULE, force_apply=True)
    masks, targets = full_masks(batch, 5), map_targets(batch, plan, 5)
    corrupted = corrupt_state(state, masks, targets)
    decoded = decode(corrupted.fields)
    sort = lambda x: x.sort(-1).values
    assert torch.allclose(sort(corrupted.fields.pointers['pi_h']), sort(state.fields.pointers['pi_h']))
    assert torch.allclose(sort(corrupted.fields.color), sort(state.fields.color))
    assert torch.equal(decoded.pi_h[masks['pi_h']], targets['pi_h'][masks['pi_h']])
    assert torch.equal(decoded.s_last[masks['s_last']], targets['s_last'][masks['s_last']])
    residual = lambda x: x - x.round()
    d_mask = masks['d']
    assert torch.allclose(residual(corrupted.fields.ticks['d'])[d_mask], residual(state.fields.ticks['d'])[d_mask], atol=1e-5)
    assert torch.equal(corrupted.hidden, state.hidden)


def test_corrupted_entries_are_detached() -> None:
    batch = small_batch(1)
    soft = torch.randn(1, 32, 32, requires_grad=True)
    _, state = random_state('D', batch)
    state.fields.pointers['pi_h'] = soft.softmax(-1)
    mask = torch.zeros(1, 32, dtype=torch.bool)
    mask[0, :5] = True
    masks = {k: torch.zeros_like(v) for k, v in candidates(batch, 3).items()}
    masks['pi_h'] = mask
    targets = {k: torch.zeros_like(v).long() if v.dtype == torch.bool else v for k, v in masks.items()}
    corrupted = corrupt_state(state, masks, targets)
    weights = torch.randn(1, 32, 32, generator=torch.Generator().manual_seed(0))
    (corrupted.fields.pointers['pi_h'] * weights).sum().backward()
    assert float(soft.grad[0, :5].abs().sum()) == 0.
    assert float(soft.grad[0, 5:].abs().sum()) > 0.


def test_bd_receive_identical_corruption_and_ac_none() -> None:
    batch = truncate(small_batch(2), 8)
    records = {}
    for group in 'ABCD':
        model, config = model_for(group)
        plan = draw_batch_plan(plan_generator(42, SCHEDULE), 7, 2, 32, SCHEDULE, force_apply=True)
        _, records[group] = rollout_loss(model, batch, plan, config)
    for key in ('masked_cells', 'error_vs_teacher'):
        assert records['B'][key] == records['D'][key] > 0, key
    assert records['A'].get('masked_cells', 0) == records['C'].get('masked_cells', 0) == 0
    assert records['B']['unmasked_changed'] == records['D']['unmasked_changed'] == 0


def test_corruption_persists_in_free_running_state() -> None:
    batch = small_batch(2)
    plan = draw_batch_plan(plan_generator(4, SCHEDULE), 95, 2, 32, SCHEDULE, force_apply=True)
    for group in 'BD':
        model, _ = model_for(group)
        model.eval()
        masks = step_masks(batch, plan, 10, True)
        assert masks is not None

        def hook(step: int, state: LoopState) -> LoopState:
            return corrupt_state(state, masks, map_targets(batch, plan, 10)) if step == 10 else state
        with torch.no_grad():
            clean = [s for _, s, _ in iterate_rollout(model, batch, 14)]
            dirty = [s for _, s, _ in iterate_rollout(model, batch, 14, hook)]
        assert torch.equal(clean[10].fields.pointers['pi_h'], dirty[10].fields.pointers['pi_h'])
        assert any(not torch.equal(clean[k].fields.color, dirty[k].fields.color)
                   or not torch.equal(clean[k].fields.pointers['pi_h'], dirty[k].fields.pointers['pi_h']) for k in (11, 12, 13, 14))
