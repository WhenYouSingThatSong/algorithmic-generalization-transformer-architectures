"""New Insertion Sort runs initialized from A_seed42.

A-TF-Continue repeats teacher forcing. A-SS-Rollout moves from teacher
forcing to full free-running. Neither run resumes an optimizer, and neither
writes the historical checkpoint.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/algorithmic-generalization-transformer-architectures')
TASK = ROOT / 'insertion_sort'
sys.path[:0] = [str(TASK), str(ROOT), str(Path(__file__).resolve().parent)]
from train_insertion import Model, dataset, loss_fn, teacher, teacher_state, train_loss
from protocol_metrics import evaluate_batch, loop_row, order_from_predecessor, rate

INIT_CKPT = TASK / 'runs/insertion_sort_v1/A_seed42/last.pt'
EXPECTED_SHA = 'b467f5b7f580dea9533281831ce992d8f159163a245dc4e5ed37c0f9e3307468'
RUNS = TASK / 'runs/insertion_sort_v2'
LOGS = TASK / 'logs/insertion_sort_v2'
REPORTS = TASK / 'reports/insertion_sort_v2'
TEST_DIR = TASK / 'reports/insertion_sort_v1/protocol_ablation_v2/test_data'
TEST_MANIFEST = TASK / 'reports/insertion_sort_v1/protocol_ablation_v2/test_manifest.json'
TRAIN_SEED = 42 + 710003
VAL_SEED = 810045
VAL_COUNT = 256
EPOCHS = 100
TRAIN_COUNT = 50000
TRAIN_BATCH = 32
EXTRA_LOOPS = 8
EXPERIMENTS = {
    'A_TF_Continue_seed42': 'teacher',
    'A_SS_Rollout_seed42': 'scheduled',
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def state_dict_hash(module):
    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        digest.update(name.encode())
        digest.update(np.ascontiguousarray(value.detach().cpu().numpy()).tobytes())
    return digest.hexdigest()


def configure_runtime(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def assert_checkpoint_untouched():
    found = sha256_file(INIT_CKPT)
    if found != EXPECTED_SHA:
        raise RuntimeError('A_seed42 hash changed: %s' % found)
    return found


def load_initialized_model(device):
    assert_checkpoint_untouched()
    saved = torch.load(INIT_CKPT, map_location='cpu', weights_only=False)
    required = {'model', 'group', 'seed'}
    if set(saved) != required:
        raise RuntimeError('unexpected checkpoint keys: %s' % sorted(saved))
    if saved['group'] != 'A' or saved['seed'] != 42:
        raise RuntimeError('checkpoint metadata is not group A seed 42')
    for banned in ('optimizer_state_dict', 'scheduler_state_dict', 'epoch', 'global_step'):
        if banned in saved:
            raise RuntimeError('checkpoint unexpectedly contains %s' % banned)
    model = Model('A', 256, 2, 16)
    model.load_state_dict(saved['model'], strict=True)
    if any(not torch.equal(value, saved['model'][name]) for name, value in model.state_dict().items()):
        raise RuntimeError('loaded weights differ from checkpoint')
    model.to(device)
    return model, state_dict_hash(model)


def schedule_probability(update, total_updates):
    """Model-feedback probability. 0 for the first 10%, then linear to 1, then 1."""
    warmup = total_updates // 10
    full_start = (total_updates * 7) // 10
    if update < warmup:
        return 0.0
    if update >= full_start:
        return 1.0
    span = max(1, full_start - warmup)
    return float(update - warmup) / float(span)


def phase_name(probability):
    if probability <= 0.0:
        return 'warmup_teacher'
    if probability >= 1.0:
        return 'full_free_running'
    return 'scheduled_sampling'


def loss_parts(pred_logits, i_logits, j_logits, parent, eye, jay):
    pred = F.cross_entropy(pred_logits.flatten(0, 1), parent.flatten())
    eye_loss = F.cross_entropy(i_logits, eye.argmax(-1))
    jay_loss = F.cross_entropy(j_logits, jay.argmax(-1))
    return pred + eye_loss + jay_loss, pred, eye_loss, jay_loss


def feedback_state(model, pred_logits, i_logits, j_logits, length, detach_state=True):
    """Hard algorithm state, legal positions only, neural hidden cleared.

    i/j heads are 128-wide. Positions at or beyond `length` are not legal
    feedback candidates. Their rate is recorded. The teacher state is not
    copied in to replace them.

    The forward value is the group-A straight-through one-hot. Training
    detaches that one-hot before the next step. A 5-update free-running
    trial let the straight-through path run across the whole horizon and
    the gradient norm became infinite, so the training step supervises each
    prediction without backpropagating through the feedback.
    """
    illegal_i = i_logits.argmax(-1) >= length
    illegal_j = j_logits.argmax(-1) >= length
    dummy = pred_logits.new_zeros(pred_logits.shape[0], length, model.hidden)
    parent, eye, jay, _hidden = model.encode(pred_logits, i_logits[:, :length], j_logits[:, :length], dummy)
    if detach_state:
        parent = parent.detach()
        eye = eye.detach()
        jay = jay.detach()
    zeros = torch.zeros(pred_logits.shape[0], length, model.hidden, device=pred_logits.device, dtype=pred_logits.dtype)
    return (parent, eye, jay, zeros), illegal_i.detach(), illegal_j.detach()


def mix_states(model_state, forced_state, use_model):
    parent = torch.where(use_model[:, None, None], model_state[0], forced_state[0])
    eye = torch.where(use_model[:, None], model_state[1], forced_state[1])
    jay = torch.where(use_model[:, None], model_state[2], forced_state[2])
    hidden = torch.zeros_like(model_state[3])
    return parent, eye, jay, hidden


def rollout_loss(model, batch, mode, probability, coins):
    length = batch['key'].shape[1]
    steps = max(1, int(batch['lengths'].max()) - 1)
    state = teacher_state(batch, 0, model)
    if float(state[3].abs().sum()) != 0.0:
        raise RuntimeError('initial hidden was not zero')
    total = pred_sum = eye_sum = jay_sum = 0.0
    exact = 0
    graphs = 0
    illegal_i = illegal_j = 0
    chain_valid = 0
    chain_count = 0
    first_fail = np.full(batch['key'].shape[0], steps, np.int64)
    failed = np.zeros(batch['key'].shape[0], dtype=bool)
    reinjections = 0
    model_feeds = 0
    hidden_violations = 0
    for step in range(steps):
        if float(state[3].abs().sum()) != 0.0:
            hidden_violations += 1
        pred_logits, i_logits, j_logits, _nxt = model.step(batch, state)
        parent, eye, jay = teacher(batch, step + 1)
        loss, pred_loss, eye_loss, jay_loss = loss_parts(pred_logits, i_logits, j_logits, parent, eye, jay)
        reference = loss_fn(pred_logits, i_logits, j_logits, parent, eye, jay)
        if not torch.allclose(loss, reference):
            raise RuntimeError('split loss diverged from loss_fn')
        total = total + loss
        pred_sum = pred_sum + pred_loss
        eye_sum = eye_sum + eye_loss
        jay_sum = jay_sum + jay_loss
        with torch.no_grad():
            pred_match = pred_logits.argmax(-1) == parent
            exact += int((pred_match.all(-1) & (i_logits.argmax(-1) == eye.argmax(-1)) & (j_logits.argmax(-1) == jay.argmax(-1))).sum())
            graphs += int(parent.shape[0])
            predicted = pred_logits.argmax(-1).detach().cpu().numpy()
            _order, valid = order_from_predecessor(predicted)
            newly = (~valid) & (~failed)
            first_fail[newly] = step
            failed |= ~valid
            chain_valid += int(valid.sum())
            chain_count += int(valid.shape[0])
        model_state, bad_i, bad_j = feedback_state(model, pred_logits, i_logits, j_logits, length, detach_state=True)
        illegal_i += int(bad_i.sum())
        illegal_j += int(bad_j.sum())
        if mode == 'teacher' or probability <= 0.0:
            state = teacher_state(batch, step + 1, model)
            reinjections += int(parent.shape[0])
        elif probability >= 1.0:
            state = model_state
            model_feeds += int(parent.shape[0])
            if float(state[3].abs().sum()) != 0.0:
                hidden_violations += 1
        else:
            use_model = coins[:, step].to(pred_logits.device) < probability
            state = mix_states(model_state, teacher_state(batch, step + 1, model), use_model)
            model_feeds += int(use_model.sum())
            reinjections += int((~use_model).sum())
    if probability >= 1.0 and reinjections != 0:
        raise RuntimeError('teacher state was reinjected during full free-running')
    denominator = max(1, steps)
    return {
        'loss': total / denominator,
        'pred_loss': float(pred_sum.detach()) / denominator,
        'i_loss': float(eye_sum.detach()) / denominator,
        'j_loss': float(jay_sum.detach()) / denominator,
        'state_exact': exact / max(1, graphs),
        'chain_valid_rate': chain_valid / max(1, chain_count),
        'illegal_i_rate': illegal_i / max(1, graphs),
        'illegal_j_rate': illegal_j / max(1, graphs),
        'effective_rollout': float(first_fail.mean()),
        'model_feedback_ratio': model_feeds / max(1, graphs),
        'teacher_reinjections': reinjections,
        'hidden_violations': hidden_violations,
        'steps': steps,
    }


def move_batch(batch, device):
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def new_optimizer(model):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _epoch: 1.0)
    return optimizer, scheduler


def grad_norm(model):
    total = torch.zeros((), device=next(model.parameters()).device)
    for parameter in model.parameters():
        if parameter.grad is not None:
            total = total + parameter.grad.detach().float().pow(2).sum()
    return float(torch.sqrt(total))


def param_norm(model):
    total = torch.zeros((), device=next(model.parameters()).device)
    for parameter in model.parameters():
        total = total + parameter.detach().float().pow(2).sum()
    return float(torch.sqrt(total))


def random_state(generator):
    state = {
        'torch': torch.get_rng_state(),
        'numpy': np.random.get_state(),
        'schedule': generator.get_state(),
    }
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state


def restore_random_state(state, generator):
    torch.set_rng_state(state['torch'])
    np.random.set_state(state['numpy'])
    generator.set_state(state['schedule'])
    if state.get('cuda') is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def checkpoint_payload(model, optimizer, scheduler, epoch, global_step, generator, config, probability, horizon, best):
    return {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'epoch': epoch,
        'global_step': global_step,
        'random_state': random_state(generator),
        'training_config': config,
        'sampling_probability': probability,
        'rollout_horizon': horizon,
        'best_validation_metric': best,
        'init_checkpoint': str(INIT_CKPT),
        'init_sha256': EXPECTED_SHA,
        'note': 'New optimization initialized from A_seed42 weights. Not a resume of historical epoch 91.',
    }


def atomic_save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.pt.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def training_config(name, mode, epochs, count, batch_size):
    total_updates = epochs * ((count + batch_size - 1) // batch_size)
    return {
        'experiment': name,
        'mode': mode,
        'init_checkpoint': str(INIT_CKPT),
        'init_sha256': EXPECTED_SHA,
        'optimizer': {'name': 'AdamW', 'lr': 0.001, 'weight_decay': 0.01},
        'scheduler': 'LambdaLR constant 1.0; historical trainer had no scheduler and no optimizer state',
        'epoch_start': 0,
        'epochs': epochs,
        'global_step_start': 0,
        'train_length': 32,
        'train_count': count,
        'train_batch': batch_size,
        'train_seed': TRAIN_SEED,
        'val_seed': VAL_SEED,
        'val_count': VAL_COUNT,
        'test_seed': 20261124,
        'test_manifest': str(TEST_MANIFEST),
        'hidden': 'reset every step; algorithm state is not reset',
        'init_algorithm_state': 'CLRS hint 0 via teacher_state',
        'loss': 'pred/i/j cross entropy, same total as loss_fn, no auxiliary loss',
        'feedback': 'group A straight-through one-hot in the forward pass, i/j logits sliced to n, state detached before the next step',
        'backward_across_feedback': False,
        'backward_note': 'Undetached straight-through across the full horizon produced an infinite gradient on the 5-update trial. Training therefore supervises every step but does not backpropagate through the fed-back state.',
        'schedule': {
            'unit': 'optimizer update',
            'warmup_fraction': 0.1,
            'ramp_fraction': 0.6,
            'full_fraction': 0.3,
            'total_updates': total_updates,
            'warmup_updates': total_updates // 10,
            'full_start_update': (total_updates * 7) // 10,
        },
        'seed': 42,
        'tf32': False,
    }


@torch.inference_mode()
def free_rollout_numpy(model, batch):
    length = batch['key'].shape[1]
    steps = length - 1 + EXTRA_LOOPS
    state = teacher_state(batch, 0, model)
    parents, eyes, jays = [], [], []
    for loop in range(steps + 1):
        if loop:
            parent, eye, jay, hidden = state
            hidden = torch.zeros_like(hidden)
            pred_logits, i_logits, j_logits, _nxt = model.step(batch, (parent, eye, jay, hidden))
            state, _bad_i, _bad_j = feedback_state(model, pred_logits, i_logits, j_logits, length)
        parents.append(state[0].argmax(-1))
        eyes.append(state[1].argmax(-1))
        jays.append(state[2].argmax(-1))
    return (
        torch.stack(parents).cpu().numpy().astype(np.int16),
        torch.stack(eyes).cpu().numpy().astype(np.int16),
        torch.stack(jays).cpu().numpy().astype(np.int16),
    )


def batches_from_npz(path, device, batch_size):
    blob = np.load(path)
    count = blob['key'].shape[0]
    for start in range(0, count, batch_size):
        stop = min(count, start + batch_size)
        yield {
            'key': torch.as_tensor(blob['key'][start:stop], device=device),
            'pos': torch.as_tensor(blob['pos'][start:stop], device=device),
            'pred': torch.as_tensor(blob['pred'][:, start:stop], device=device),
            'i': torch.as_tensor(blob['i'][:, start:stop], device=device),
            'j': torch.as_tensor(blob['j'][:, start:stop], device=device),
            'lengths': torch.as_tensor(blob['lengths'][start:stop], device=device),
            'out': torch.as_tensor(blob['out'][start:stop], device=device),
        }


def evaluate_model(model, batches, length):
    model.eval()
    totals = []
    pooled = None
    for batch in batches:
        parent, eye, jay = free_rollout_numpy(model, batch)
        hint_i = batch['i'].argmax(-1).cpu().numpy()
        hint_j = batch['j'].argmax(-1).cpu().numpy()
        rows, sample = evaluate_batch(
            parent, eye, jay, batch['key'].cpu().numpy(), batch['pred'].cpu().numpy(), hint_i, hint_j,
        )
        if not totals:
            totals = rows
        else:
            for index, row in enumerate(rows):
                for key, value in row.items():
                    totals[index][key] += int(value)
        if pooled is None:
            pooled = {key: value.astype(np.int64) for key, value in sample.items()}
        else:
            for key, value in sample.items():
                pooled[key] = np.concatenate((pooled[key], value.astype(np.int64)))
    summary = loop_row(length, length - 1, totals[length - 1])
    summary['pooled_state_recovery'] = rate(int(pooled['state_EC'].sum()), int(pooled['state_E'].sum()))
    summary['pooled_state_regression'] = rate(int(pooled['state_CE'].sum()), int(pooled['state_C'].sum()))
    summary['pooled_state_persistence'] = rate(int(pooled['state_EE'].sum()), int(pooled['state_E'].sum()))
    summary['pooled_state_stability'] = rate(int(pooled['state_CC'].sum()), int(pooled['state_C'].sum()))
    summary['pooled_field_recovery'] = rate(int(pooled['hint_EC'].sum()), int(pooled['hint_E'].sum()))
    summary['pooled_field_regression'] = rate(int(pooled['hint_CE'].sum()), int(pooled['hint_C'].sum()))
    summary['pooled_field_persistence'] = rate(int(pooled['hint_EE'].sum()), int(pooled['hint_E'].sum()))
    summary['pooled_field_stability'] = rate(int(pooled['hint_CC'].sum()), int(pooled['hint_C'].sum()))
    return [loop_row(length, index, row) for index, row in enumerate(totals)], summary


def better_validation(candidate, incumbent):
    if incumbent is None:
        return True
    keys = ('sorting_success_rate', 'exact_sequence_accuracy', 'algorithm_state_exact_rate', 'pointer_accuracy_hint')
    return tuple(candidate[key] or -1.0 for key in keys) > tuple(incumbent[key] or -1.0 for key in keys)


def append_jsonl(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        handle.write(json.dumps(record) + '\n')


def train_experiment(name, device, epochs, count, batch_size, updates_limit, log_handle, directory=None):
    mode = EXPERIMENTS[name]
    out = directory or (RUNS / name)
    if out.resolve() == INIT_CKPT.parent.resolve():
        raise RuntimeError('refusing to write into the historical checkpoint directory')
    config = training_config(name, mode, epochs, count, batch_size)
    model, init_hash = load_initialized_model(device)
    optimizer, scheduler = new_optimizer(model)
    generator = torch.Generator(device='cpu')
    generator.manual_seed(420017)
    best = None
    start_epoch = 0
    global_step = 0
    existing = out / 'last.pt'
    if existing.exists():
        saved = torch.load(existing, map_location='cpu', weights_only=False)
        if saved['training_config']['experiment'] != name:
            raise RuntimeError('existing checkpoint belongs to another experiment')
        model.load_state_dict(saved['model_state_dict'])
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        scheduler.load_state_dict(saved['scheduler_state_dict'])
        restore_random_state(saved['random_state'], generator)
        start_epoch = int(saved['epoch'])
        global_step = int(saved['global_step'])
        best = saved['best_validation_metric']
        log_handle.write('resume epoch=%d step=%d\n' % (start_epoch, global_step))
    else:
        log_handle.write('init %s hash=%s from A_seed42, epoch=0, no historical optimizer\n' % (name, init_hash))
    log_handle.flush()
    train_batches = dataset(32, TRAIN_SEED, count, batch_size, torch.device('cpu'))
    val_batches = dataset(32, VAL_SEED, min(VAL_COUNT, count), min(16, batch_size), torch.device('cpu'))
    total_updates = epochs * len(train_batches)
    config['schedule']['total_updates'] = total_updates
    config['schedule']['warmup_updates'] = total_updates // 10
    config['schedule']['full_start_update'] = (total_updates * 7) // 10
    config['init_weight_hash'] = init_hash
    (out / 'training_config.json').parent.mkdir(parents=True, exist_ok=True)
    (out / 'training_config.json').write_text(json.dumps(config, indent=2))
    log_path = (LOGS / '_trial' / (name + '.jsonl')) if directory is not None else (LOGS / (name + '.jsonl'))
    for epoch in range(start_epoch, epochs):
        model.train()
        sums = {key: 0.0 for key in (
            'loss', 'pred_loss', 'i_loss', 'j_loss', 'state_exact', 'chain_valid_rate',
            'illegal_i_rate', 'illegal_j_rate', 'effective_rollout', 'model_feedback_ratio',
        )}
        reinjections = 0
        hidden_violations = 0
        last_probability = 0.0
        gradient = 0.0
        ran = 0
        epoch_start = time.time()
        for batch in train_batches:
            if updates_limit is not None and global_step >= updates_limit:
                break
            probability = 0.0 if mode == 'teacher' else schedule_probability(global_step, total_updates)
            last_probability = probability
            horizon = max(1, int(batch['lengths'].max()) - 1)
            coins = torch.rand((batch['key'].shape[0], horizon), generator=generator)
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            stats = rollout_loss(model, batch, mode, probability, coins)
            loss = stats['loss']
            if not torch.isfinite(loss):
                raise RuntimeError('nonfinite loss at step %d' % global_step)
            loss.backward()
            gradient = grad_norm(model)
            optimizer.step()
            scheduler.step()
            for key in sums:
                sums[key] += float(loss.detach() if key == 'loss' else stats[key])
            reinjections += int(stats['teacher_reinjections'])
            hidden_violations += int(stats['hidden_violations'])
            ran += 1
            global_step += 1
        if ran == 0:
            break
        model.eval()
        val_rows, val_summary = evaluate_model(
            model, (move_batch(batch, device) for batch in val_batches), 32,
        )
        if better_validation(val_summary, best):
            best = {key: val_summary[key] for key in (
                'sorting_success_rate', 'exact_sequence_accuracy', 'algorithm_state_exact_rate', 'pointer_accuracy_hint', 'pointer_accuracy_final',
            )}
            best['epoch'] = epoch + 1
            atomic_save(out / 'best.pt', checkpoint_payload(
                model, optimizer, scheduler, epoch + 1, global_step, generator, config, last_probability, 31, best,
            ))
        atomic_save(out / 'last.pt', checkpoint_payload(
            model, optimizer, scheduler, epoch + 1, global_step, generator, config, last_probability, 31, best,
        ))
        record = {
            'experiment': name,
            'epoch': epoch + 1,
            'global_step': global_step,
            'phase': phase_name(0.0 if mode == 'teacher' else last_probability),
            'sampling_probability': 0.0 if mode == 'teacher' else last_probability,
            'lr': optimizer.param_groups[0]['lr'],
            'grad_norm': gradient,
            'param_norm': param_norm(model),
            'seconds': time.time() - epoch_start,
            'validation': val_summary,
            'best_validation_metric': best,
        }
        for key, value in sums.items():
            record[key] = value / ran
        record['teacher_reinjections'] = reinjections
        record['hidden_violations'] = hidden_violations
        record['batches'] = ran
        append_jsonl(log_path, record)
        log_handle.write(json.dumps(record) + '\n')
        log_handle.flush()
        assert_checkpoint_untouched()
        if updates_limit is not None and global_step >= updates_limit:
            break
    return init_hash


def gpu_snapshot():
    if not torch.cuda.is_available():
        return []
    rows = []
    for index in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(index)
        rows.append({'index': index, 'free_bytes': int(free), 'total_bytes': int(total)})
    return rows


def smoke_cpu(log_handle):
    configure_runtime(42)
    device = torch.device('cpu')
    first, first_hash = load_initialized_model(device)
    second, second_hash = load_initialized_model(device)
    if first_hash != second_hash:
        raise RuntimeError('paired initialization hashes differ')
    for left, right in zip(first.parameters(), second.parameters()):
        if not torch.equal(left, right):
            raise RuntimeError('paired initialization tensors differ')
    batch = dataset(8, 1, 4, 2, device)[0]
    first.eval()
    configure_runtime(123)
    reference = train_loss(first, batch)
    configure_runtime(123)
    coins = torch.zeros((batch['key'].shape[0], max(1, int(batch['lengths'].max()) - 1)))
    stats = rollout_loss(first, batch, 'teacher', 0.0, coins)
    if not torch.allclose(stats['loss'], reference):
        raise RuntimeError('teacher rollout loss %s != train_loss %s' % (float(stats['loss']), float(reference)))
    group_c = Model('C', 256, 2, 16).to(device)
    group_c.load_state_dict(first.state_dict())
    crashed = None
    try:
        train_loss(group_c, batch)
    except RuntimeError as exc:
        crashed = str(exc)
    if crashed is None or 'stack' not in crashed:
        raise RuntimeError('group C was expected to fail on the 128-wide i/j feedback, got %s' % crashed)
    probe = Model('A', 256, 2, 16).to(device)
    probe.load_state_dict(first.state_dict())
    probe.train()
    probe.zero_grad(set_to_none=True)
    state = teacher_state(batch, 0, probe)
    pred_logits, i_logits, j_logits, _nxt = probe.step(batch, state)
    state, _bad_i, _bad_j = feedback_state(
        probe, pred_logits, i_logits, j_logits, batch['key'].shape[1], detach_state=False,
    )
    pred_logits, i_logits, j_logits, _nxt = probe.step(batch, state)
    parent, eye, jay = teacher(batch, 2)
    loss, _pred, _eye, _jay = loss_parts(pred_logits, i_logits, j_logits, parent, eye, jay)
    loss.backward()
    crossed = float(probe.pred_head.weight.grad.abs().sum()) > 0.0
    hidden_grad = float(probe.hidden_in.weight.grad.abs().sum()) if probe.hidden_in.weight.grad is not None else 0.0
    if not crossed:
        raise RuntimeError('straight-through did not carry gradient into pred_head')
    probabilities = [schedule_probability(step, 1000) for step in (0, 99, 100, 400, 699, 700, 999)]
    if probabilities[0] != 0.0 or probabilities[1] != 0.0 or probabilities[-2] != 1.0 or probabilities[-1] != 1.0:
        raise RuntimeError('schedule anchors failed: %s' % probabilities)
    free_stats = rollout_loss(first, batch, 'scheduled', 1.0, torch.rand((batch['key'].shape[0], 7)))
    if free_stats['teacher_reinjections'] != 0 or free_stats['model_feedback_ratio'] != 1.0:
        raise RuntimeError('full free-running still saw teacher feedback: %s' % free_stats)
    if free_stats['hidden_violations'] != 0:
        raise RuntimeError('hidden was not reset')
    blob = np.load(TEST_DIR / 'n32.npz')
    if blob['key'].shape != (1024, 32) or blob['pred'].shape[1] != 1024:
        raise RuntimeError('saved test set shape changed')
    if not np.array_equal(blob['pred'][31], blob['out']):
        raise RuntimeError('terminal hint does not match output')
    result = {
        'cpu_smoke': 'PASS',
        'init_hash': first_hash,
        'paired_init_equal': True,
        'teacher_loss_matches_train_loss': True,
        'group_c_error': crashed,
        'straight_through_reaches_pred_head': crossed,
        'hidden_in_grad_abs_sum_when_hidden_reset': hidden_grad,
        'schedule_probes': probabilities,
        'full_free_running_reinjections': free_stats['teacher_reinjections'],
        'checkpoint_sha256': assert_checkpoint_untouched(),
    }
    log_handle.write(json.dumps(result) + '\n')
    log_handle.flush()
    (REPORTS / 'cpu_smoke.json').write_text(json.dumps(result, indent=2))
    return result


def smoke_gpu(log_handle):
    if not torch.cuda.is_available():
        result = {'gpu_smoke': 'SKIP', 'reason': 'cuda unavailable'}
        log_handle.write(json.dumps(result) + '\n')
        return result
    snapshot = gpu_snapshot()
    eligible = [row for row in snapshot if row['free_bytes'] > 4 * (1024 ** 3)]
    if not eligible:
        result = {'gpu_smoke': 'SKIP', 'reason': 'no GPU has 4GiB free', 'gpus': snapshot}
        log_handle.write(json.dumps(result) + '\n')
        return result
    chosen = max(eligible, key=lambda row: row['free_bytes'])
    device = torch.device('cuda:%d' % chosen['index'])
    torch.cuda.set_per_process_memory_fraction(0.05, chosen['index'])
    try:
        configure_runtime(42)
        model, init_hash = load_initialized_model(device)
        batch = move_batch(dataset(8, 1, 4, 2, torch.device('cpu'))[0], device)
        model.train()
        optimizer, _scheduler = new_optimizer(model)
        coins = torch.rand((batch['key'].shape[0], max(1, int(batch['lengths'].max()) - 1)))
        optimizer.zero_grad(set_to_none=True)
        stats = rollout_loss(model, batch, 'scheduled', 1.0, coins)
        stats['loss'].backward()
        optimizer.step()
        finite = bool(torch.isfinite(stats['loss']).item())
        result = {
            'gpu_smoke': 'PASS' if finite else 'FAIL',
            'device': str(device),
            'free_bytes_before': chosen['free_bytes'],
            'init_hash': init_hash,
            'loss': float(stats['loss'].detach()),
            'teacher_reinjections': stats['teacher_reinjections'],
            'memory_fraction_cap': 0.05,
        }
    except RuntimeError as exc:
        result = {'gpu_smoke': 'FAIL', 'device': str(device), 'error': str(exc), 'gpus': snapshot}
    log_handle.write(json.dumps(result) + '\n')
    log_handle.flush()
    (REPORTS / 'gpu_smoke.json').write_text(json.dumps(result, indent=2))
    assert_checkpoint_untouched()
    return result


def reference_eval(device, lengths, log_handle):
    model, _hash = load_initialized_model(device)
    model.eval()
    rows = []
    loops = []
    for length in lengths:
        loop_rows, summary = evaluate_model(model, batches_from_npz(TEST_DIR / ('n%d.npz' % length), device, 16), length)
        summary['experiment'] = 'A_seed42_reference'
        summary['n'] = length
        rows.append(summary)
        for row in loop_rows:
            row['experiment'] = 'A_seed42_reference'
            loops.append(row)
        log_handle.write('reference n=%d pointer_final=%s sorting=%s\n' % (
            length, summary['pointer_accuracy_final'], summary['sorting_success_rate']))
        log_handle.flush()
        del loop_rows
    (REPORTS / 'reference_eval.json').write_text(json.dumps(rows, indent=2))
    (REPORTS / 'reference_loops.json').write_text(json.dumps(loops))
    assert_checkpoint_untouched()
    return rows


def write_static_config():
    REPORTS.mkdir(parents=True, exist_ok=True)
    payload = {
        'project_root_requested': '/nfs-data/sdd/cuiyuehan/loop_self_correction/new',
        'project_root_used': str(ROOT),
        'reason': 'the requested new/ directory is not on disk; the checkpoint and A1-A4 test set are under algorithmic-generalization-transformer-architectures',
        'experiments': {
            name: training_config(name, mode, EPOCHS, TRAIN_COUNT, TRAIN_BATCH)
            for name, mode in EXPERIMENTS.items()
        },
        'historical_checkpoint_keys': ['model', 'group', 'seed'],
        'does_not_resume_epoch_91': True,
        'bfs_dfs_untouched': True,
    }
    (REPORTS / 'experiment_config.json').write_text(json.dumps(payload, indent=2))
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('write-config', 'smoke-cpu', 'smoke-gpu', 'reference-eval', 'train', 'trial'))
    parser.add_argument('--experiment', choices=tuple(EXPERIMENTS))
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--count', type=int, default=TRAIN_COUNT)
    parser.add_argument('--batch-size', type=int, default=TRAIN_BATCH)
    parser.add_argument('--updates', type=int, default=None)
    parser.add_argument('--lengths', type=int, nargs='+', default=[32])
    args = parser.parse_args()
    REPORTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    log_path = REPORTS / 'execution.log'
    with log_path.open('a') as handle:
        handle.write('\n# %s %s\n' % (time.strftime('%Y-%m-%d %H:%M:%S'), args.stage))
        if args.stage == 'write-config':
            write_static_config()
            handle.write('wrote experiment_config.json\n')
        elif args.stage == 'smoke-cpu':
            write_static_config()
            print(json.dumps(smoke_cpu(handle)))
        elif args.stage == 'smoke-gpu':
            print(json.dumps(smoke_gpu(handle)))
        elif args.stage == 'reference-eval':
            print(json.dumps(reference_eval(torch.device(args.device), args.lengths, handle)))
        elif args.stage in ('train', 'trial'):
            if args.experiment is None:
                raise SystemExit('train requires --experiment')
            directory = None
            if args.stage == 'trial':
                directory = RUNS / '_trial' / args.experiment
            else:
                snapshot = gpu_snapshot()
                handle.write('gpu snapshot %s\n' % json.dumps(snapshot))
                if str(args.device).startswith('cuda'):
                    index = torch.device(args.device).index or 0
                    free = next(row['free_bytes'] for row in snapshot if row['index'] == index)
                    if free < 12 * (1024 ** 3):
                        raise SystemExit('GPU %d has only %d free bytes; formal training was not started' % (index, free))
                    import subprocess
                    query = subprocess.check_output(
                        ['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'], text=True,
                    )
                    util = int(query.splitlines()[index].strip())
                    if util >= 50:
                        raise SystemExit('GPU %d utilization is %d%%; formal training was not started' % (index, util))
            configure_runtime(42)
            train_experiment(
                args.experiment, torch.device(args.device), args.epochs, args.count, args.batch_size,
                args.updates, handle, directory,
            )
        assert_checkpoint_untouched()
        handle.write('checkpoint sha unchanged %s\n' % EXPECTED_SHA)


if __name__ == '__main__':
    main()
