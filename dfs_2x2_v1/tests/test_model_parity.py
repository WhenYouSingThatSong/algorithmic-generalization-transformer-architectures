"""2x2 design guarantees: equal capacity, equal rollout policy, matched corruption."""
from pathlib import Path
from typing import Dict

import torch

from build_model import build_model
from dfs_corruption import CorruptionConfig, corrupt_anchor
from dfs_looped_model import CONTINUOUS_FEEDBACK_MODES, FeedbackOptions, prepare_graph
from dfs_rollout import plan_windows, run_windows
from dfs_state import compute_field_losses, decode_fields, slice_teacher
from dfs_torch_data import load_split, slice_batch

SMOKE_DIR: Path = Path(__file__).resolve().parents[1] / 'runs/smoke_data'
GROUP_NAMES: tuple = ('A', 'B', 'C', 'D')
WINDOW: int = 8


def load_smoke_batch(node_count: int = 32, size: int = 4) -> Dict[str, torch.Tensor]:
    split = load_split(SMOKE_DIR / f'smoke_n{node_count}.npz')
    return slice_batch(split, torch.arange(size), torch.device('cpu'))


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def test_all_groups_have_identical_parameters() -> None:
    models = {g: build_model(g) for g in GROUP_NAMES}
    shapes = {g: {k: tuple(v.shape) for k, v in m.state_dict().items()} for g, m in models.items()}
    assert all(shapes[g] == shapes['A'] for g in GROUP_NAMES)
    counts = {g: count_parameters(m) for g, m in models.items()}
    assert len(set(counts.values())) == 1
    print('parameter count per group', counts['A'])


def gradient_reaching_anchor(group_name: str, options: FeedbackOptions) -> float:
    torch.manual_seed(0)
    model = build_model(group_name, options).eval()
    batch = load_smoke_batch()
    graph = prepare_graph(batch['A'], batch['pos'])
    anchor = model.encode_anchor(slice_teacher(batch, torch.full((4,), 10)), graph).detach().requires_grad_()
    logits, latent = model.step(anchor, graph)
    second_logits, _ = model.step(model.feed_back(logits, latent, graph), graph)
    loss = sum(v.sum() for v in compute_field_losses(second_logits, slice_teacher(batch, torch.full((4,), 12))).values())
    anchor_gradient = torch.autograd.grad(loss, anchor, allow_unused=True)[0]
    return 0. if anchor_gradient is None else float(anchor_gradient.abs().sum())


def test_feedback_gradient_paths() -> None:
    no_gradient = FeedbackOptions(discrete_gradient='none')
    assert gradient_reaching_anchor('A', no_gradient) == 0. and gradient_reaching_anchor('B', no_gradient) == 0.
    straight_through = FeedbackOptions(discrete_gradient='straight_through')
    assert gradient_reaching_anchor('A', straight_through) > 0.
    for mode in CONTINUOUS_FEEDBACK_MODES:
        options = FeedbackOptions(continuous_feedback=mode)
        assert gradient_reaching_anchor('C', options) > 0. and gradient_reaching_anchor('D', options) > 0.


def test_discrete_feedback_is_exactly_categorical() -> None:
    torch.manual_seed(0)
    model = build_model('A').eval()
    batch = load_smoke_batch()
    graph = prepare_graph(batch['A'], batch['pos'])
    with torch.no_grad():
        logits, latent = model.step(model.encode_anchor(slice_teacher(batch, torch.full((4,), 10)), graph), graph)
        expected = model.encode_anchor(decode_fields(logits), graph)
        actual = model.feed_back(logits, latent, graph)
    assert torch.allclose(actual, expected, atol=1e-5)


def test_windows_cover_every_transition_once() -> None:
    for offset in range(WINDOW):
        plan = plan_windows(95, WINDOW, offset)
        covered = torch.cat([torch.arange(s, e) for s, e in zip(plan.starts, plan.ends)])
        assert torch.equal(covered, torch.arange(95))
        assert int((plan.ends - plan.starts).max()) <= WINDOW


def test_rollout_policy_is_identical_across_groups() -> None:
    batch = load_smoke_batch()
    stats = {}
    for group_name in GROUP_NAMES:
        torch.manual_seed(1)
        result = run_windows(build_model(group_name), batch, WINDOW, 3, None, torch.Generator().manual_seed(5))
        stats[group_name] = (result.teacher_inputs, result.model_steps)
    assert len(set(stats.values())) == 1
    assert stats['A'] == (4 * len(plan_windows(95, WINDOW, 3).starts), 4 * 95)


def test_b_and_d_receive_identical_corruption() -> None:
    batch = load_smoke_batch()
    starts = torch.tensor([5, 17, 40, 77])
    anchor, previous = slice_teacher(batch, starts), slice_teacher(batch, starts - 1)
    config = CorruptionConfig(batch_probability=1.0, cell_probability=1.0)
    first, first_record = corrupt_anchor(anchor, previous, starts > 0, config, torch.Generator().manual_seed(9))
    second, second_record = corrupt_anchor(anchor, previous, starts > 0, config, torch.Generator().manual_seed(9))
    for name, value in first.as_dict().items():
        assert torch.equal(value, getattr(second, name))
    for name in first_record.changed:
        assert torch.equal(first_record.changed[name], second_record.changed[name])
        assert bool((first_record.changed[name] <= first_record.selected[name]).all())
        assert bool((first_record.selected[name] <= first_record.candidate[name]).all())
    assert sum(int(m.sum()) for m in first_record.changed.values()) > 0


def test_groups_without_correction_never_corrupt() -> None:
    batch = load_smoke_batch()
    config = CorruptionConfig(batch_probability=1.0, cell_probability=1.0)
    for group_name in ('A', 'C'):
        result = run_windows(build_model(group_name), batch, WINDOW, 0, config, torch.Generator().manual_seed(2))
        assert result.corruption is None


def test_train_step_and_size_generalization_shapes() -> None:
    config = CorruptionConfig(batch_probability=1.0, cell_probability=0.5)
    for group_name in GROUP_NAMES:
        model = build_model(group_name).train()
        result = run_windows(model, load_smoke_batch(), WINDOW, 2, config, torch.Generator().manual_seed(3))
        result.loss.backward()
        assert torch.isfinite(result.loss)
        assert all(p.grad is not None for n, p in model.named_parameters() if 'heads' in n)
        if model.group.has_self_correction:
            assert result.recovery_by_step and result.recovery_by_step[0]['changed_cells'] > 0
        for node_count in (64, 128):
            batch = load_smoke_batch(node_count, 2)
            with torch.no_grad():
                larger = run_windows(model.eval(), batch, 2, 0, None, torch.Generator().manual_seed(4))
            assert torch.isfinite(larger.loss)
