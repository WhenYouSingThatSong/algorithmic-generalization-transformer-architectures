"""Discrete vs continuous feedback values and gradient paths."""
from tests.helpers import fixed_test_batch
import torch
from core.contract import build_config
from models.corruption import empty_plan, teacher
from models.looped_bfs import build_model
from models.rollout import rollout_loss, rollout_steps, step_losses


def models(capacity: str = '2L256') -> dict:
    out = {}
    for group in 'AC':
        torch.manual_seed(0)
        out[group] = build_model(build_config(capacity, group)).eval()
    return out


def test_feedback_values():
    b = fixed_test_batch(32, 8)
    report = {}
    for group, model in models().items():
        pl, rl, z = model.step(b, model.initial(b))
        parent, reach, hidden = model.feedback(pl, rl, z)
        if group == 'A':
            assert torch.equal(parent, torch.nn.functional.one_hot(pl.argmax(-1), 32).float()), 'discrete parent must be exactly one-hot'
            assert torch.equal(reach, (rl > 0).float()) and torch.equal(hidden, torch.zeros_like(z))
        else:
            assert torch.allclose(parent, pl.softmax(-1)) and torch.allclose(reach, rl.sigmoid()) and torch.equal(hidden, z)
        report[group] = dict(parent_row_max_mean=float(parent.max(-1).values.mean()), hidden_abs_mean=float(hidden.abs().mean()))
    return report


def test_hidden_channel_used_only_by_continuous():
    b = fixed_test_batch(32, 8)
    report = {}
    for group, model in models().items():
        model.zero_grad()
        loss, _ = rollout_loss(model, b, empty_plan(rollout_steps(b), 8, 32), build_config('2L256', group))
        loss.backward()
        grad = model.hidden_input.weight.grad
        report[group] = None if grad is None else float(grad.abs().sum())
    assert report['A'] is None and report['C'] > 0
    return report


def test_cross_step_gradient_exists_in_both_latents():
    b = fixed_test_batch(32, 8)
    report = {}
    for group, model in models().items():
        state = model.initial(b)
        pl1, rl1, z1 = model.step(b, state)
        pl1.retain_grad()
        pl2, rl2, _ = model.step(b, model.feedback(pl1, rl1, z1))
        pointer, reach = step_losses(pl2, rl2, *teacher(b, 2))
        (pointer.mean()+reach.mean()).backward()
        report[group] = float(pl1.grad.abs().sum())
        assert report[group] > 0
    return dict(step1_logit_grad_from_step2_loss=report,
                note='discrete uses straight-through; magnitudes differ by construction')


def test_static_off_removes_graph_input_only():
    b = fixed_test_batch(32, 4)
    model = models()['C']
    state = model.initial(b)
    changed = dict(b, adj=torch.ones_like(b['adj']), s=torch.zeros_like(b['s']))
    with torch.no_grad():
        off_a, off_b = model.step(b, state, static_off=True), model.step(changed, state, static_off=True)
        on_a, on_b = model.step(b, state), model.step(changed, state)
    assert torch.equal(off_a[0], off_b[0]) and torch.equal(off_a[1], off_b[1])
    assert not torch.equal(on_a[0], on_b[0])
    return 'static_off output invariant to adj/source; normal step is not'
