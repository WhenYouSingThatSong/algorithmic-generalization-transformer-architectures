"""Historical checkpoints: new code must reproduce old forward rollouts, losses and gradients."""
from tests.helpers import NEW_GROUP_FOR_LATENT, OLD_RUNS, load_old_checkpoint, old_modules, fixed_test_batch
import torch
from core.contract import build_config
from models.corruption import empty_plan
from models.looped_bfs import build_model
from models.rollout import rollout_loss, rollout_steps

LOOPS: int = 6
TOLERANCE: float = 1e-5


def pair(name: str):
    path, kind, old_group, capacity, latent = OLD_RUNS[name]
    top, core = old_modules(kind)
    state = load_old_checkpoint(path)['model']
    old = top.Model(old_group)
    old.load_state_dict(state, strict=True)
    config = build_config(capacity, NEW_GROUP_FOR_LATENT[latent])
    new = build_model(config)
    new.load_state_dict(state, strict=True)
    return old.eval(), new.eval(), core, config, latent


@torch.no_grad()
def rollout_difference(old, new, b) -> dict:
    old_state, new_state = old.initial(b), new.initial(b)
    worst, decoded_equal = 0., True
    for _ in range(LOOPS):
        old_pl, old_rl, old_state = old.step(b, old_state)
        new_pl, new_rl, z = new.step(b, new_state)
        new_state = new.feedback(new_pl, new_rl, z)
        worst = max(worst, float((old_pl-new_pl).abs().max()), float((old_rl-new_rl).abs().max()))
        decoded_equal &= torch.equal(old_pl.argmax(-1), new_pl.argmax(-1)) and torch.equal(old_rl > 0, new_rl > 0)
        worst = max(worst, float((old_state[0]-new_state[0]).abs().max()), float((old_state[2]-new_state[2]).abs().max()))
    return dict(max_abs_diff=worst, decoded_equal=decoded_equal)


def loss_and_gradient_difference(old, new, core, config, latent, b) -> dict:
    old.zero_grad()
    new.zero_grad()
    old_loss = core.train_loss(old, b, 0., .5, .1)
    mode = 'teacher_forced' if latent == 'discrete' else 'free_running'
    new_loss, _ = rollout_loss(new, b, empty_plan(rollout_steps(b), *b['s'].shape), config, mode=mode)
    old_loss.backward()
    new_loss.backward()
    old_grads = {k: p.grad for k, p in old.named_parameters()}
    grad_diff = max(float((old_grads[k]-p.grad).abs().max()) for k, p in new.named_parameters() if p.grad is not None)
    missing = sorted(k for k, p in new.named_parameters() if (p.grad is None) != (old_grads[k] is None))
    return dict(mode=mode, old_loss=float(old_loss), new_loss=float(new_loss), loss_diff=abs(float(old_loss-new_loss)),
                max_grad_diff=grad_diff, grad_presence_mismatch=missing)


def check(name: str) -> dict:
    old, new, core, config, latent = pair(name)
    report = dict(latent=latent, capacity=config['capacity'])
    for n, count in ((32, 32), (128, 4)):
        result = rollout_difference(old, new, fixed_test_batch(n, count))
        assert result['decoded_equal'] and result['max_abs_diff'] < TOLERANCE, (name, n, result)
        report[f'rollout_n{n}'] = result
    result = loss_and_gradient_difference(old, new, core, config, latent, fixed_test_batch(32, 32))
    assert result['loss_diff'] < TOLERANCE and result['max_grad_diff'] < 1e-4 and not result['grad_presence_mismatch'], (name, result)
    report['loss_gradient'] = result
    return report


def test_old_A_2L256():
    return check('A_2L256')


def test_old_AL_4L384():
    return check('AL_4L384')


def test_old_B_4L384():
    return check('B_4L384')


def test_old_C_2L256():
    return check('C_2L256')


def test_old_D_phase2_2L256():
    return check('D_phase2_2L256')
