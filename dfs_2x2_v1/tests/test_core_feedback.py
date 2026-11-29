"""Discrete vs continuous feedback values, gradient paths, equivalence with DfsLoopedModel, equal capacity."""
import torch
from core_helpers import model_for, small_batch, truncate

from core.corruption import empty_plan
from core.losses import cell_losses, field_means, weighted_step_loss
from core.rollout import rollout_loss
from core.state import encode, feedback, initial_state, teacher_fields
from dfs_looped_model import prepare_graph

EXPECTED_PARAMETERS = {'2L256': 2_526_226, '4L384': 9_395_730}


def first_step(group: str, batch):
    model, config = model_for(group)
    model.eval()
    graph = prepare_graph(batch['A'], batch['pos'])
    logits, latent = model.step(encode(model, initial_state(model, batch), graph), graph)
    return model, config, graph, logits, latent


def test_discrete_feedback_is_bit_exact_categorical() -> None:
    batch = small_batch(2)
    model, _, _, logits, latent = first_step('A', batch)
    state = feedback(model, logits, latent)
    for name, value in state.fields.pointers.items():
        assert torch.equal(value, torch.nn.functional.one_hot(logits.pointers[name].argmax(-1), 32).float()), name
    assert torch.equal(state.fields.color, torch.nn.functional.one_hot(logits.color.argmax(-1), 3).float())
    for name, value in state.fields.masks.items():
        assert torch.equal(value, torch.nn.functional.one_hot(logits.mask_one[name].argmax(-1), 32).float()), name
    assert torch.equal(state.fields.ticks['d'], logits.ticks['d'].detach().clamp_min(0).round())
    assert torch.equal(state.hidden, torch.zeros_like(latent))


def test_continuous_feedback_is_soft_plus_hidden() -> None:
    batch = small_batch(2)
    model, _, _, logits, latent = first_step('C', batch)
    state = feedback(model, logits, latent)
    assert torch.allclose(state.fields.pointers['pi_h'], logits.pointers['pi_h'].softmax(-1))
    assert torch.allclose(state.fields.masks['s_last'], logits.mask_one['s_last'].softmax(-1))
    assert torch.equal(state.fields.ticks['f'], logits.ticks['f'].clamp_min(0)) and torch.equal(state.hidden, latent)


def test_encoding_matches_the_shared_model_feed_back() -> None:
    batch = small_batch(2)
    for group in 'AC':
        model, _, graph, logits, latent = first_step(group, batch)
        with torch.no_grad():
            ours = encode(model, feedback(model, logits, latent), graph)
            theirs = model.feed_back(logits, latent, graph)
            anchor = model.encode_anchor(teacher_fields(batch, 0), graph)
        assert torch.allclose(ours, theirs, atol=1e-5), group
        assert torch.equal(encode(model, initial_state(model, batch), graph), anchor)


def test_hidden_channel_is_used_only_by_continuous_groups() -> None:
    batch = truncate(small_batch(2), 6)
    grads = {}
    for group in 'AC':
        model, config = model_for(group)
        loss, _ = rollout_loss(model, batch, empty_plan(5, 2, 32), config)
        loss.backward()
        grad = model.hidden_input.weight.grad
        grads[group] = None if grad is None else float(grad.abs().sum())
    assert grads['A'] is None and grads['C'] > 0


def test_cross_step_gradient_exists_in_both_latents() -> None:
    batch = small_batch(2)
    for group in 'AC':
        model, config, graph, logits, latent = first_step(group, batch)
        model.train(False)
        logits.pointers['pi_h'].retain_grad()
        second, _ = model.step(encode(model, feedback(model, logits, latent), graph), graph)
        weighted_step_loss(field_means(cell_losses(second, teacher_fields(batch, 2))), config['loss']['field_weights']).backward()
        assert float(logits.pointers['pi_h'].grad.abs().sum()) > 0, group


def test_four_groups_have_identical_parameter_inventories() -> None:
    for capacity, expected in EXPECTED_PARAMETERS.items():
        shapes = {}
        for group in 'ABCD':
            model, _ = model_for(group, capacity)
            shapes[group] = {k: tuple(v.shape) for k, v in model.state_dict().items()}
            assert sum(p.numel() for p in model.parameters()) == expected, (capacity, group)
        assert shapes['A'] == shapes['B'] == shapes['C'] == shapes['D']
