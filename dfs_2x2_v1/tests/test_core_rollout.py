"""Full free-running rollout: 3n-1 steps, no teacher input after hint 0, loss formula, eval consistency."""
import torch
from core_helpers import model_for, small_batch, truncate

from core.corruption import empty_plan
from core.data import take
from core.evaluation import evaluate_free_rollout, iterate_rollout
from core.losses import cell_losses, field_means, weighted_step_loss, tick_divisor
from core.rollout import rollout_loss, rollout_steps
from core.state import teacher_fields


def test_full_length_free_rollout_trains_every_group() -> None:
    batch = small_batch(1)
    for group in 'ABCD':
        model, config = model_for(group)
        loss, record = rollout_loss(model, batch, empty_plan(95, 1, 32), config)
        loss.backward()
        assert record['steps'] == rollout_steps(batch) == 95 and torch.isfinite(loss)
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_loss_equals_mean_over_steps_of_weighted_field_means() -> None:
    batch = truncate(small_batch(2), 7)
    model, config = model_for('C')
    model.eval()
    loss, _ = rollout_loss(model, batch, empty_plan(6, 2, 32), config)
    with torch.no_grad():
        manual = sum(weighted_step_loss(field_means(cell_losses(logits, teacher_fields(batch, loop), tick_divisor(config['loss'], batch['pos'].shape[1]))), config['loss']['field_weights'])
                     for loop, _, logits in iterate_rollout(model, batch, 6) if loop) / 6
    assert torch.allclose(loss, manual, rtol=1e-5)


def test_teacher_hints_after_hint_zero_never_enter_the_inputs() -> None:
    batch = truncate(small_batch(2), 10)
    scrambled = dict(batch)
    for key in ('pi_h', 's_prev', 'color', 'd', 'f', 's', 'u', 'v', 's_last', 'time'):
        value = batch[key].clone()
        value[:, 1:] = value[:, 1:].flip(1)
        scrambled[key] = value
    for group in 'AD':
        model, config = model_for(group)
        model.eval()
        with torch.no_grad():
            first = [l.pointers['pi_h'] for k, _, l in iterate_rollout(model, batch, 9) if k]
            second = [l.pointers['pi_h'] for k, _, l in iterate_rollout(model, scrambled, 9) if k]
            loss_a, _ = rollout_loss(model, batch, empty_plan(9, 2, 32), config)
            loss_b, _ = rollout_loss(model, scrambled, empty_plan(9, 2, 32), config)
        assert all(torch.equal(a, b) for a, b in zip(first, second))
        assert not torch.isclose(loss_a, loss_b)


def test_validation_loss_equals_training_rollout_in_eval_mode() -> None:
    batch = small_batch(2)
    model, config = model_for('B')
    model.eval()
    with torch.no_grad():
        loss, record = rollout_loss(model, batch, empty_plan(95, 2, 32), config)
        summary = evaluate_free_rollout(model, [batch], config)['summary']
    assert abs(summary['loss'] - float(loss)) < 1e-4 * max(1., float(loss))
    assert abs(summary['loss_pi_h'] - record['loss_pi_h']) < 1e-5 * max(1., record['loss_pi_h'])
    assert summary['loops'] == 95 and summary['uses_oracle_length'] is False


def rollout_gradients(group: str, batch, window, steps: int):
    model, config = model_for(group)
    model.eval()
    config['rollout']['bptt_window'] = window
    loss, _ = rollout_loss(model, batch, empty_plan(steps, 2, 32), config)
    loss.backward()
    return loss.detach(), [p.grad.clone() for p in model.parameters() if p.grad is not None]


def test_bptt_window_changes_gradients_but_not_the_forward_rollout() -> None:
    long_batch, short_batch = truncate(small_batch(2), 17), truncate(small_batch(2), 9)
    for group in 'AC':
        full_loss, full_grads = rollout_gradients(group, long_batch, 'none', 16)
        cut_loss, cut_grads = rollout_gradients(group, long_batch, 8, 16)
        assert torch.allclose(full_loss, cut_loss, rtol=1e-6)
        assert any(not torch.allclose(a, b) for a, b in zip(full_grads, cut_grads))
        _, short_full = rollout_gradients(group, short_batch, 'none', 8)
        _, short_cut = rollout_gradients(group, short_batch, 8, 8)
        assert all(torch.allclose(a, b) for a, b in zip(short_full, short_cut))


def test_batches_with_mixed_lengths_are_rejected() -> None:
    data = {k: v.clone() for k, v in small_batch(2).items()}
    data['lengths'][1] = 50
    try:
        take(data, torch.arange(2), torch.device('cpu'))
    except ValueError:
        return
    raise AssertionError('mixed trajectory lengths must be rejected')
