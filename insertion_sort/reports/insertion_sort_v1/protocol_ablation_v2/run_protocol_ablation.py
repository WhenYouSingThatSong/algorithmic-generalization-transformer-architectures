"""Free-running Insertion Sort protocol ablation. Evaluation only.

Protocols share one saved test set and the A_seed42 checkpoint.
original: Model.initial predecessor / i / j
clrs:     teacher hint 0 predecessor / i / j
carry:    feed the previous encoder output z
reset:    zero only that hidden tensor before each forward
"""
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/new')
TASK = ROOT / 'insertion_sort'
OUT = TASK / 'reports/insertion_sort_v1/protocol_ablation_v2'
sys.path[:0] = [str(TASK), str(ROOT)]
from train_insertion import Model, dataset, teacher_state

CKPT = TASK / 'runs/insertion_sort_v1/A_seed42/last.pt'
TEST_SEED = 20261124
TEST_COUNT = 1024
BATCH = 16
EXTRA_LOOPS = 8
LENGTHS = (32, 64, 128)
PROTOCOLS = (
    ('A1', 'original', 'carry'),
    ('A2', 'clrs', 'carry'),
    ('A3', 'original', 'reset'),
    ('A4', 'clrs', 'reset'),
)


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
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def fixed_encode(model, pred_logits, i_logits, j_logits, hidden, length):
    """Legal-domain decode copied from the repaired evaluator."""
    assert pred_logits.shape[-2:] == (length, length)
    assert i_logits.shape[-1] == j_logits.shape[-1] == 128
    return model.encode(pred_logits, i_logits[:, :length], j_logits[:, :length], hidden)


def order_from_predecessor(predecessor):
    """Reject malformed chains. Do not repair them by sorting or matching."""
    predecessor = np.asarray(predecessor)
    batch, length = predecessor.shape
    index = np.arange(length)[None, :]
    valid = ((predecessor >= 0) & (predecessor < length)).all(1)
    roots = predecessor == index
    valid &= roots.sum(1) == 1
    counts = np.zeros((batch, length), np.int64)
    successor = np.full((batch, length), -1, np.int64)
    for node in range(length):
        selected = (predecessor[:, node] != node) & (predecessor[:, node] >= 0) & (predecessor[:, node] < length)
        rows = np.flatnonzero(selected)
        counts[rows, predecessor[rows, node]] += 1
        successor[rows, predecessor[rows, node]] = node
    valid &= (counts <= 1).all(1)
    cursor = roots.argmax(1)
    order = np.full((batch, length), -1, np.int64)
    visited = np.zeros((batch, length), bool)
    for step in range(length):
        ok = (cursor >= 0) & (cursor < length)
        rows = np.flatnonzero(ok)
        valid[rows] &= ~visited[rows, cursor[rows]]
        visited[rows, cursor[rows]] = True
        order[rows, step] = cursor[rows]
        nxt = np.full(batch, -1, np.int64)
        nxt[rows] = successor[rows, cursor[rows]]
        cursor = nxt
    valid &= visited.all(1)
    return order, valid


def initial_state(model, batch, init_mode):
    if init_mode == 'original':
        return model.initial(batch)
    if init_mode == 'clrs':
        return teacher_state(batch, 0, model)
    raise ValueError(init_mode)


def load_model(device):
    saved = torch.load(CKPT, map_location='cpu', weights_only=False)
    if saved['group'] != 'A' or saved['seed'] != 42:
        raise RuntimeError('checkpoint metadata is not A/seed42')
    model = Model('A', 256, 2, 16)
    model.load_state_dict(saved['model'], strict=True)
    mismatched = [name for name, value in model.state_dict().items() if not torch.equal(value, saved['model'][name])]
    if mismatched:
        raise RuntimeError('state_dict mismatch: ' + ','.join(mismatched))
    model.to(device).eval()
    model.requires_grad_(False)
    if model.training:
        raise RuntimeError('model stayed in train mode')
    return model


def configure_runtime():
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


@torch.inference_mode()
def rollout(model, batch, init_mode, hidden_mode):
    length = batch['key'].shape[1]
    steps = length - 1 + EXTRA_LOOPS
    state = initial_state(model, batch, init_mode)
    parents, eyes, jays = [], [], []
    fed_abs, out_abs = [], []
    raw_invalid = 0
    for loop in range(steps + 1):
        if loop:
            pred, eye, jay, hidden = state
            if hidden_mode == 'reset':
                hidden = torch.zeros_like(hidden)
            elif hidden_mode != 'carry':
                raise ValueError(hidden_mode)
            if pred.shape[1:] != (length, length) or eye.shape[1:] != (length,) or jay.shape[1:] != (length,):
                raise RuntimeError('algorithm state shape drifted: %s %s %s' % (tuple(pred.shape), tuple(eye.shape), tuple(jay.shape)))
            fed_abs.append(float(hidden.abs().sum()))
            pred_logits, i_logits, j_logits, nxt = model.step(batch, (pred, eye, jay, hidden))
            raw_invalid += int((i_logits.argmax(-1) >= length).sum() + (j_logits.argmax(-1) >= length).sum())
            state = fixed_encode(model, pred_logits, i_logits, j_logits, nxt[3], length)
            out_abs.append(float(state[3].abs().sum()))
        else:
            fed_abs.append(float(state[3].abs().sum()))
            out_abs.append(float(state[3].abs().sum()))
        parents.append(state[0].argmax(-1))
        eyes.append(state[1].argmax(-1))
        jays.append(state[2].argmax(-1))
    parent = torch.stack(parents).cpu().numpy().astype(np.int16)
    eye = torch.stack(eyes).cpu().numpy().astype(np.int16)
    jay = torch.stack(jays).cpu().numpy().astype(np.int16)
    hidden_count = int(np.prod(state[3].shape))
    return parent, eye, jay, raw_invalid, np.asarray(fed_abs) / hidden_count, np.asarray(out_abs) / hidden_count


def empty_counts():
    return dict(graphs=0, nodes=0, pointer_final=0, pointer_hint=0, element=0, exact=0, sorted=0, valid=0,
                state_exact=0, i_correct=0, j_correct=0, on_hint_not_only_final=0, ahead_final_not_hint=0,
                state_EC=0, state_CE=0, state_EE=0, state_CC=0, state_E=0, state_C=0,
                hint_EC=0, hint_CE=0, hint_EE=0, hint_CC=0, hint_E=0, hint_C=0,
                final_EC=0, final_CE=0, final_EE=0, final_CC=0, final_E=0, final_C=0,
                unchanged=0, oscillating=0)


def accumulate(total, part):
    for key, value in part.items():
        total[key] = total.get(key, 0) + int(value)


def transition_counts(previous, current):
    """previous/current are boolean arrays broadcast to the same shape."""
    error_to_correct = int((~previous & current).sum())
    correct_to_error = int((previous & ~current).sum())
    error_to_error = int((~previous & ~current).sum())
    correct_to_correct = int((previous & current).sum())
    return error_to_correct, correct_to_error, error_to_error, correct_to_correct, int((~previous).sum()), int(previous.sum())


def evaluate_batch(parent, eye, jay, key, hint_pred, hint_i, hint_j):
    """Return per-loop count dicts and per-sample primary / pooled transition counts."""
    time_steps, batch, length = parent.shape
    final = hint_pred[length - 1]
    hint_index = np.minimum(np.arange(time_steps), length - 1)
    aligned = hint_pred[hint_index]
    node_hint = parent == aligned
    node_final = parent == final[None, :, :]
    i_ok = eye == hint_i[hint_index]
    j_ok = jay == hint_j[hint_index]
    state_exact = node_hint.all(-1) & i_ok & j_ok
    target = np.argsort(key, axis=1, kind='stable')
    target_values = np.take_along_axis(key, target, axis=1)
    rows = []
    for loop in range(time_steps):
        order, valid = order_from_predecessor(parent[loop])
        values = np.take_along_axis(key, np.maximum(order, 0), axis=1)
        exact = valid & (order == target).all(1)
        sorted_ok = valid & (np.diff(values, axis=1) >= 0).all(1)
        element = ((values == target_values) & valid[:, None]).sum(1)
        ahead = node_final[loop] & ~node_hint[loop]
        counts = dict(
            graphs=batch, nodes=key.size,
            pointer_final=int(node_final[loop].sum()), pointer_hint=int(node_hint[loop].sum()),
            element=int(element.sum()), exact=int(exact.sum()), sorted=int(sorted_ok.sum()), valid=int(valid.sum()),
            state_exact=int(state_exact[loop].sum()), i_correct=int(i_ok[loop].sum()), j_correct=int(j_ok[loop].sum()),
            on_hint_not_only_final=int(node_hint[loop].sum()), ahead_final_not_hint=int(ahead.sum()),
        )
        if loop:
            for prefix, prev, cur in (
                ('state', state_exact[loop - 1], state_exact[loop]),
                ('hint', node_hint[loop - 1], node_hint[loop]),
                ('final', node_final[loop - 1], node_final[loop]),
            ):
                ec, ce, ee, cc, errors, corrects = transition_counts(prev, cur)
                counts.update({
                    prefix + '_EC': ec, prefix + '_CE': ce, prefix + '_EE': ee, prefix + '_CC': cc,
                    prefix + '_E': errors, prefix + '_C': corrects,
                })
            same_parent = (parent[loop] == parent[loop - 1]).all(1)
            counts['unchanged'] = int((same_parent & (eye[loop] == eye[loop - 1]) & (jay[loop] == jay[loop - 1])).sum())
            if loop >= 2:
                counts['oscillating'] = int(((parent[loop] == parent[loop - 2]).all(1) & ~same_parent).sum())
            else:
                counts['oscillating'] = 0
        rows.append(counts)
    primary = length - 1
    order, valid = order_from_predecessor(parent[primary])
    values = np.take_along_axis(key, np.maximum(order, 0), axis=1)
    main = slice(0, length - 1)
    sample = {
        'pointer_final': node_final[primary].sum(1).astype(np.int32),
        'pointer_hint': node_hint[primary].sum(1).astype(np.int32),
        'valid': valid.astype(np.int8),
        'exact': (valid & (order == target).all(1)).astype(np.int8),
        'sorted': (valid & (np.diff(values, axis=1) >= 0).all(1)).astype(np.int8),
        'element': ((values == target_values) & valid[:, None]).sum(1).astype(np.int32),
        'state_exact': state_exact[primary].astype(np.int8),
    }
    sample['state_EC'] = (~state_exact[main] & state_exact[1:length]).sum(0).astype(np.int32)
    sample['state_E'] = (~state_exact[main]).sum(0).astype(np.int32)
    sample['state_CE'] = (state_exact[main] & ~state_exact[1:length]).sum(0).astype(np.int32)
    sample['state_C'] = state_exact[main].sum(0).astype(np.int32)
    sample['hint_EC'] = (~node_hint[main] & node_hint[1:length]).sum((0, 2)).astype(np.int32)
    sample['hint_E'] = (~node_hint[main]).sum((0, 2)).astype(np.int32)
    sample['hint_CE'] = (node_hint[main] & ~node_hint[1:length]).sum((0, 2)).astype(np.int32)
    sample['hint_C'] = node_hint[main].sum((0, 2)).astype(np.int32)
    sample['final_EC'] = (~node_final[main] & node_final[1:length]).sum((0, 2)).astype(np.int32)
    sample['final_E'] = (~node_final[main]).sum((0, 2)).astype(np.int32)
    sample['final_CE'] = (node_final[main] & ~node_final[1:length]).sum((0, 2)).astype(np.int32)
    sample['final_C'] = node_final[main].sum((0, 2)).astype(np.int32)
    # re-degradation: recovered at loop t (t=1..n-2) and incorrect again at t+1
    if length >= 3:
        recovered = ~state_exact[0:length - 2] & state_exact[1:length - 1]
        sample['state_recovered'] = recovered.sum(0).astype(np.int32)
        sample['state_recovered_then_lost'] = (recovered & ~state_exact[2:length]).sum(0).astype(np.int32)
        recovered_h = ~node_hint[0:length - 2] & node_hint[1:length - 1]
        sample['hint_recovered'] = recovered_h.sum((0, 2)).astype(np.int32)
        sample['hint_recovered_then_lost'] = (recovered_h & ~node_hint[2:length]).sum((0, 2)).astype(np.int32)
    else:
        sample['state_recovered'] = np.zeros(batch, np.int32)
        sample['state_recovered_then_lost'] = np.zeros(batch, np.int32)
        sample['hint_recovered'] = np.zeros(batch, np.int32)
        sample['hint_recovered_then_lost'] = np.zeros(batch, np.int32)
    return rows, sample


def rate(numerator, denominator):
    if denominator == 0:
        return None
    return numerator / denominator


def loop_row(length, loop, counts, fed_mean, out_mean):
    element_given_valid = rate(counts['element'], counts['valid'] * length)
    row = {
        'n': length,
        'loop': loop,
        'pointer_accuracy_final': rate(counts['pointer_final'], counts['nodes']),
        'pointer_accuracy_hint': rate(counts['pointer_hint'], counts['nodes']),
        'valid_complete_chain_rate': rate(counts['valid'], counts['graphs']),
        'element_position_accuracy_illegal_as_failure': rate(counts['element'], counts['nodes']),
        'element_position_accuracy_given_valid_chain': element_given_valid,
        'exact_sequence_accuracy': rate(counts['exact'], counts['graphs']),
        'sorting_success_rate': rate(counts['sorted'], counts['graphs']),
        'algorithm_state_exact_rate': rate(counts['state_exact'], counts['graphs']),
        'i_accuracy': rate(counts['i_correct'], counts['graphs']),
        'j_accuracy': rate(counts['j_correct'], counts['graphs']),
        'ahead_of_hint_rate': rate(counts['ahead_final_not_hint'], counts['nodes']),
        'hidden_fed_abs_mean': fed_mean,
        'hidden_out_abs_mean': out_mean,
        'graphs': counts['graphs'],
        'nodes': counts['nodes'],
        'valid_graphs': counts['valid'],
    }
    if loop:
        for unit, prefix in (('algorithm_state', 'state'), ('predecessor_vs_hint', 'hint'), ('predecessor_vs_final', 'final')):
            row[prefix + '_EC'] = counts[prefix + '_EC']
            row[prefix + '_CE'] = counts[prefix + '_CE']
            row[prefix + '_EE'] = counts[prefix + '_EE']
            row[prefix + '_CC'] = counts[prefix + '_CC']
            row[prefix + '_E'] = counts[prefix + '_E']
            row[prefix + '_C'] = counts[prefix + '_C']
            row[prefix + '_recovery_rate'] = rate(counts[prefix + '_EC'], counts[prefix + '_E'])
            row[prefix + '_regression_rate'] = rate(counts[prefix + '_CE'], counts[prefix + '_C'])
        row['state_unchanged_rate'] = rate(counts['unchanged'], counts['graphs'])
        row['predecessor_oscillation_rate'] = rate(counts['oscillating'], counts['graphs'])
    return row


def test_path(length):
    return OUT / 'test_data' / ('n%d.npz' % length)


def build_test_set():
    data_dir = OUT / 'test_data'
    data_dir.mkdir(parents=True, exist_ok=True)
    if (OUT / 'test_manifest.json').exists() and all(test_path(length).exists() for length in LENGTHS):
        return json.loads((OUT / 'test_manifest.json').read_text())
    manifest = {
        'generator': 'train_insertion.dataset -> clrs.build_sampler insertion_sort, then Sampler.next(batch) with replacement',
        'seed': TEST_SEED,
        'count': TEST_COUNT,
        'batch': BATCH,
        'lengths': [],
        'historical_eval_seed': 910003,
        'historical_trajectories_present': False,
        'note': 'This is a new shared diagnostic set. It is not a replay of the unsaved historical eval_recovery trajectories.',
    }
    for length in LENGTHS:
        path = test_path(length)
        if path.exists():
            blob = np.load(path)
            if blob['key'].shape != (TEST_COUNT, length):
                raise RuntimeError('existing test set has unexpected shape: ' + str(path))
        else:
            print('BUILD', length, flush=True)
            started = time.time()
            batches = dataset(length, TEST_SEED, TEST_COUNT, BATCH, torch.device('cpu'))
            key = np.concatenate([b['key'].numpy() for b in batches], axis=0)
            pos = np.concatenate([b['pos'].numpy() for b in batches], axis=0)
            pred = np.concatenate([b['pred'].numpy() for b in batches], axis=1)
            eye = np.concatenate([b['i'].numpy() for b in batches], axis=1)
            jay = np.concatenate([b['j'].numpy() for b in batches], axis=1)
            out = np.concatenate([b['out'].numpy() for b in batches], axis=0)
            lengths = np.concatenate([b['lengths'].numpy() for b in batches], axis=0)
            if key.shape[0] != TEST_COUNT or not np.all(lengths == length):
                raise RuntimeError('test set construction failed for n=%d' % length)
            if not np.array_equal(pred[length - 1], out):
                raise RuntimeError('terminal hint does not match output')
            sample_id = np.arange(TEST_COUNT, dtype=np.int32)
            np.savez_compressed(path, key=key, pos=pos, pred=pred, i=eye, j=jay, out=out, lengths=lengths, sample_id=sample_id)
            print('BUILT', length, 'seconds', round(time.time() - started, 1), flush=True)
        blob = np.load(path)
        keys = blob['key']
        unique = {}
        for index, row in enumerate(keys):
            unique.setdefault(row.tobytes(), []).append(int(index))
        duplicate_groups = [ids for ids in unique.values() if len(ids) > 1]
        manifest['lengths'].append({
            'n': length,
            'records': int(keys.shape[0]),
            'unique_inputs': len(unique),
            'duplicate_records': int(sum(len(ids) for ids in duplicate_groups)),
            'duplicate_groups': len(duplicate_groups),
            'max_multiplicity': max(len(ids) for ids in unique.values()),
            'sha256': sha256_file(path),
            'sample_id': '0..%d in dataset() batch order' % (TEST_COUNT - 1),
        })
        print('TEST', json.dumps(manifest['lengths'][-1]), flush=True)
    (OUT / 'test_manifest.json').write_text(json.dumps(manifest, indent=2))
    config = {
        'checkpoint': str(CKPT),
        'checkpoint_sha256_at_config_write': sha256_file(CKPT),
        'architecture': {'group': 'A', 'hidden': 256, 'layers': 2, 'heads': 16, 'position': 'NoPE'},
        'protocols': [
            {'tag': tag, 'init_mode': init_mode, 'hidden_mode': hidden_mode, 'directory': '%s_%s_%s' % (tag, init_mode, hidden_mode)}
            for tag, init_mode, hidden_mode in PROTOCOLS
        ],
        'test_seed': TEST_SEED,
        'test_count': TEST_COUNT,
        'batch': BATCH,
        'lengths': list(LENGTHS),
        'main_model_steps': 'n-1',
        'extra_loops': EXTRA_LOOPS,
        'primary_metric_loop': 'n-1',
        'pointer_decode': 'fixed_encode: predecessor logits already [:, :, :n]; i/j logits sliced to [:, :n] before softmax/argmax',
        'teacher_forcing': False,
        'model_mode': 'eval',
        'gradient': False,
        'optimizer_created': False,
        'tf32': False,
        'historical_eval_seed': 910003,
        'historical_result_reused_as_ablation': False,
        'init_original': 'Model.initial: identity predecessor, i=j=one-hot at 0, hidden 0',
        'init_clrs': 'teacher_state(batch, 0): hint-0 predecessor [0,0,1,...,n-2], same i/j, hidden 0',
        'hidden_carry': 'state slot h is encoder output z from the previous step',
        'hidden_reset': 'replace only h with zeros immediately before step; keep predicted p/i/j',
    }
    (OUT / 'experiment_config.json').write_text(json.dumps(config, indent=2))
    return manifest


def load_test(length, device, limit):
    blob = np.load(test_path(length))
    count = TEST_COUNT if limit <= 0 else min(limit, TEST_COUNT)
    batches = []
    for start in range(0, count, BATCH if limit <= 0 else min(BATCH, count)):
        stop = min(start + (BATCH if limit <= 0 else min(BATCH, count)), count)
        batches.append({
            'key': torch.as_tensor(blob['key'][start:stop], device=device),
            'pos': torch.as_tensor(blob['pos'][start:stop], device=device),
            'pred': torch.as_tensor(blob['pred'][:, start:stop], device=device),
            'i': torch.as_tensor(blob['i'][:, start:stop], device=device),
            'j': torch.as_tensor(blob['j'][:, start:stop], device=device),
            'lengths': torch.as_tensor(blob['lengths'][start:stop], device=device),
            'out': torch.as_tensor(blob['out'][start:stop], device=device),
            'sample_id': blob['sample_id'][start:stop],
        })
    return blob, batches


def run_protocol(init_mode, hidden_mode, device, limit, tag):
    configure_runtime()
    before = sha256_file(CKPT)
    model = load_model(device)
    initial_hash = state_dict_hash(model)
    name = '%s_%s_%s' % (tag, init_mode, hidden_mode)
    dest = OUT / name
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / 'metrics.json').exists() and limit <= 0:
        raise RuntimeError('refusing to overwrite ' + str(dest / 'metrics.json'))
    print('RUN', name, device, 'limit', limit, flush=True)
    metrics = {
        'protocol': name, 'tag': tag, 'init_mode': init_mode, 'hidden_mode': hidden_mode,
        'checkpoint': str(CKPT), 'checkpoint_sha256_before': before,
        'state_dict_hash_before': initial_hash, 'device': device, 'batch': BATCH if limit <= 0 else min(BATCH, limit),
        'extra_loops': EXTRA_LOOPS, 'primary_loop': 'n-1', 'teacher_forcing': False,
        'lengths': [],
    }
    loop_rows = []
    prediction_records = []
    for length in LENGTHS:
        blob, batches = load_test(length, torch.device(device), limit)
        totals = [empty_counts() for _ in range(length + EXTRA_LOOPS)]
        fed_sum = np.zeros(length + EXTRA_LOOPS)
        out_sum = np.zeros(length + EXTRA_LOOPS)
        graph_count = 0
        raw_invalid = 0
        parents, eyes, jays = [], [], []
        sample_parts = []
        sample_ids = []
        for batch_index, batch in enumerate(batches):
            parent, eye, jay, invalid, fed_mean, out_mean = rollout(model, batch, init_mode, hidden_mode)
            raw_invalid += invalid
            key = batch['key'].detach().cpu().numpy()
            hint_pred = batch['pred'].detach().cpu().numpy()
            hint_i = batch['i'].argmax(-1).detach().cpu().numpy()
            hint_j = batch['j'].argmax(-1).detach().cpu().numpy()
            rows, sample = evaluate_batch(parent, eye, jay, key, hint_pred, hint_i, hint_j)
            for loop, counts in enumerate(rows):
                accumulate(totals[loop], counts)
                fed_sum[loop] += fed_mean[loop] * parent.shape[1]
                out_sum[loop] += out_mean[loop] * parent.shape[1]
            graph_count += parent.shape[1]
            parents.append(parent)
            eyes.append(eye)
            jays.append(jay)
            sample_parts.append(sample)
            sample_ids.append(batch['sample_id'])
            if batch_index % 8 == 0:
                print('BATCH', name, length, batch_index, flush=True)
        fed = fed_sum / graph_count
        produced = out_sum / graph_count
        rows = [loop_row(length, loop, totals[loop], float(fed[loop]), float(produced[loop])) for loop in range(length + EXTRA_LOOPS)]
        loop_rows.extend(rows)
        primary = rows[length - 1]
        if limit <= 0:
            trajectory = dest / ('trajectories_n%d.npz' % length)
            np.savez_compressed(
                trajectory,
                parent=np.concatenate(parents, axis=1),
                i=np.concatenate(eyes, axis=1),
                j=np.concatenate(jays, axis=1),
                sample_id=np.concatenate(sample_ids),
            )
            merged = {key: np.concatenate([part[key] for part in sample_parts]) for key in sample_parts[0]}
            np.savez_compressed(dest / ('samples_n%d.npz' % length), sample_id=np.concatenate(sample_ids), **merged)
            prediction_records.extend(prediction_records_for(
                length, np.concatenate(parents, axis=1), np.concatenate(eyes, axis=1), np.concatenate(jays, axis=1),
                merged, np.concatenate(sample_ids)))
            trajectory_hash = sha256_file(trajectory)
        else:
            trajectory_hash = None
        metrics['lengths'].append({
            'n': length,
            'records': graph_count,
            'primary_loop': length - 1,
            'primary': primary,
            'final_extra_loop': rows[-1],
            'first_model_step': rows[1],
            'raw_invalid_control_argmax_count': raw_invalid,
            'hidden_fed_abs_mean_loop0': float(fed[0]),
            'hidden_fed_abs_mean_loop1': float(fed[1]),
            'hidden_fed_abs_mean_loop2': float(fed[2]),
            'hidden_out_abs_mean_loop1': float(produced[1]),
            'trajectory_sha256': trajectory_hash,
        })
        print('RESULT', name, length, json.dumps(primary), flush=True)
    after = sha256_file(CKPT)
    metrics.update(
        checkpoint_sha256_after=after,
        state_dict_hash_after=state_dict_hash(model),
        state_dict_unchanged=state_dict_hash(model) == initial_hash,
        all_grads_none=all(parameter.grad is None for parameter in model.parameters()),
        any_parameter_requires_grad=any(parameter.requires_grad for parameter in model.parameters()),
        training_performed=False,
        optimizer_steps=0,
    )
    if after != before or not metrics['state_dict_unchanged'] or not metrics['all_grads_none'] or metrics['any_parameter_requires_grad']:
        raise RuntimeError('checkpoint or parameters changed during evaluation')
    if limit <= 0:
        (dest / 'metrics.json').write_text(json.dumps(metrics, indent=2))
        (dest / 'predictions.json').write_text(json.dumps({
            'description': 'Primary-loop decoded predecessor, i, and j for every test record. Full per-loop trajectories are the trajectories_n*.npz files.',
            'records': prediction_records,
        }))
        write_csv(dest / 'loop_accuracy.csv', loop_rows)
        write_recovery_csv(dest / 'error_recovery.csv', loop_rows, name)
    return metrics, loop_rows


def prediction_records_for(length, parent, eye, jay, sample, sample_id):
    primary = length - 1
    records = []
    for index in range(parent.shape[1]):
        records.append({
            'n': length,
            'sample_id': int(sample_id[index]),
            'primary_loop': primary,
            'predecessor': parent[primary, index].astype(int).tolist(),
            'i': int(eye[primary, index]),
            'j': int(jay[primary, index]),
            'pointer_correct_nodes': int(sample['pointer_final'][index]),
            'valid_complete_chain': int(sample['valid'][index]),
            'exact_sequence': int(sample['exact'][index]),
            'sorting_success': int(sample['sorted'][index]),
            'element_correct_positions': int(sample['element'][index]),
            'algorithm_state_exact': int(sample['state_exact'][index]),
        })
    return records


def write_csv(path, rows):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ('NA' if row.get(key) is None else row.get(key)) for key in fields})


def write_recovery_csv(path, rows, protocol):
    units = (('algorithm_state', 'state'), ('predecessor_vs_hint', 'hint'), ('predecessor_vs_final', 'final'))
    out_rows = []
    for row in rows:
        if row['loop'] == 0:
            continue
        for unit, prefix in units:
            out_rows.append({
                'protocol': protocol, 'n': row['n'], 'loop': row['loop'], 'unit': unit,
                'EC': row.get(prefix + '_EC'), 'CE': row.get(prefix + '_CE'),
                'EE': row.get(prefix + '_EE'), 'CC': row.get(prefix + '_CC'),
                'prev_error': row.get(prefix + '_E'), 'prev_correct': row.get(prefix + '_C'),
                'recovery_rate': 'NA' if row.get(prefix + '_recovery_rate') is None else row.get(prefix + '_recovery_rate'),
                'regression_rate': 'NA' if row.get(prefix + '_regression_rate') is None else row.get(prefix + '_regression_rate'),
            })
    write_csv(path, out_rows)


def smoke(device):
    """Eight shared samples, all four protocols, plus an A1 match against the repaired evaluator."""
    configure_runtime()
    before = sha256_file(CKPT)
    model = load_model(device)
    limit = 8
    stored = {}
    for tag, init_mode, hidden_mode in PROTOCOLS:
        _, rows = run_protocol(init_mode, hidden_mode, device, limit, tag)
        stored[(init_mode, hidden_mode)] = rows
        print('SMOKE_PROTOCOL_OK', tag, flush=True)
    blob, batches = load_test(32, torch.device(device), limit)
    batch = batches[0]
    parent, eye, jay, _, fed, produced = rollout(model, batch, 'original', 'carry')
    sys.path.insert(0, str(TASK / 'reports/insertion_sort_v1/eval_recovery'))
    from evaluate_existing import rollout as legacy_rollout
    legacy_parent, legacy_i, legacy_j, _ = legacy_rollout(model, batch, 32 - 1 + EXTRA_LOOPS)
    if not (np.array_equal(parent, legacy_parent) and np.array_equal(eye, legacy_i) and np.array_equal(jay, legacy_j)):
        raise RuntimeError('A1 rollout diverges from evaluate_existing.rollout')
    clrs_parent, _, _, _, clrs_fed, _ = rollout(model, batch, 'clrs', 'reset')
    expected = np.arange(32)
    expected[1:] -= 1
    if not np.all(parent[0] == np.arange(32)[None, :]):
        raise RuntimeError('original loop0 predecessor is not identity')
    if not np.all(clrs_parent[0] == expected[None, :]):
        raise RuntimeError('clrs loop0 predecessor is not hint 0')
    if fed[0] != 0 or fed[1] != 0 or not np.all(clrs_fed == 0):
        raise RuntimeError('hidden reset/first-step zero check failed')
    if produced[1] <= 0:
        raise RuntimeError('encoder hidden was identically zero; carry and reset would be confounded')
    for length in LENGTHS:
        carry = {(row['loop']): row for row in stored[('original', 'carry')] if row['n'] == length}
        reset = {(row['loop']): row for row in stored[('original', 'reset')] if row['n'] == length}
        for loop in (0, 1):
            for key in ('pointer_accuracy_final', 'pointer_accuracy_hint', 'algorithm_state_exact_rate'):
                if carry[loop][key] != reset[loop][key]:
                    raise RuntimeError('original carry/reset diverged before hidden can matter')
        clrs_carry = {(row['loop']): row for row in stored[('clrs', 'carry')] if row['n'] == length}
        clrs_reset = {(row['loop']): row for row in stored[('clrs', 'reset')] if row['n'] == length}
        for loop in (0, 1):
            for key in ('pointer_accuracy_final', 'pointer_accuracy_hint', 'algorithm_state_exact_rate'):
                if clrs_carry[loop][key] != clrs_reset[loop][key]:
                    raise RuntimeError('clrs carry/reset diverged before hidden can matter')
    if sha256_file(CKPT) != before:
        raise RuntimeError('checkpoint changed during smoke')
    print('SMOKE_PASS', flush=True)


def pooled(rows, length, prefix):
    selected = [row for row in rows if row['n'] == length and 1 <= row['loop'] <= length - 1 and prefix + '_EC' in row]
    errors = sum(row[prefix + '_E'] for row in selected)
    corrects = sum(row[prefix + '_C'] for row in selected)
    ec = sum(row[prefix + '_EC'] for row in selected)
    ce = sum(row[prefix + '_CE'] for row in selected)
    ee = sum(row[prefix + '_EE'] for row in selected)
    cc = sum(row[prefix + '_CC'] for row in selected)
    return dict(EC=ec, CE=ce, EE=ee, CC=cc, prev_error=errors, prev_correct=corrects,
                recovery_rate=rate(ec, errors), regression_rate=rate(ce, corrects))


def cluster_ids(keys):
    groups = {}
    for index, row in enumerate(keys):
        groups.setdefault(row.tobytes(), []).append(index)
    return list(groups.values())


def bootstrap_difference(left, right, clusters, seed, repeats=2000):
    """Cluster bootstrap of the record-weighted mean difference. Loops are not resampled."""
    rng = np.random.default_rng(seed)
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    observed = float(left.mean() - right.mean())
    draws = np.empty(repeats, np.float64)
    for draw in range(repeats):
        chosen = rng.integers(0, len(clusters), len(clusters))
        index = np.concatenate([clusters[item] for item in chosen])
        draws[draw] = left[index].mean() - right[index].mean()
    low, high = np.quantile(draws, [0.025, 0.975])
    return {'estimate': observed, 'ci95_low': float(low), 'ci95_high': float(high), 'repeats': repeats,
            'clusters': len(clusters), 'records': int(left.shape[0])}


def analyze():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summary_rows = []
    recovery_rows = []
    curves = {}
    bootstrap = {}
    tags = []
    for tag, init_mode, hidden_mode in PROTOCOLS:
        name = '%s_%s_%s' % (tag, init_mode, hidden_mode)
        dest = OUT / name
        metrics = json.loads((dest / 'metrics.json').read_text())
        with (dest / 'loop_accuracy.csv').open() as handle:
            rows = list(csv.DictReader(handle))
        parsed = []
        for row in rows:
            item = {'n': int(row['n']), 'loop': int(row['loop'])}
            for key, value in row.items():
                if key in ('n', 'loop'):
                    continue
                item[key] = None if value in ('', 'NA') else float(value)
            parsed.append(item)
        curves[tag] = parsed
        tags.append(tag)
        for length in LENGTHS:
            primary = next(item for item in metrics['lengths'] if item['n'] == length)['primary']
            samples = np.load(dest / ('samples_n%d.npz' % length))
            keys = np.load(test_path(length))['key']
            summary_rows.append({
                'protocol': name,
                'tag': tag,
                'init_mode': init_mode,
                'hidden_mode': hidden_mode,
                'n': length,
                'records': TEST_COUNT,
                'unique_inputs': len({row.tobytes() for row in keys}),
                'predecessor_pointer_accuracy': primary['pointer_accuracy_final'],
                'valid_complete_chain_rate': primary['valid_complete_chain_rate'],
                'element_position_accuracy_illegal_as_failure': primary['element_position_accuracy_illegal_as_failure'],
                'element_position_accuracy_given_valid_chain': primary['element_position_accuracy_given_valid_chain'],
                'exact_sequence_accuracy': primary['exact_sequence_accuracy'],
                'sorting_success_rate': primary['sorting_success_rate'],
                'algorithm_state_exact_rate': primary['algorithm_state_exact_rate'],
                'hint_pointer_accuracy': primary['pointer_accuracy_hint'],
                'loop1_hint_pointer_accuracy': next(item for item in metrics['lengths'] if item['n'] == length)['first_model_step']['pointer_accuracy_hint'],
                'loop1_final_pointer_accuracy': next(item for item in metrics['lengths'] if item['n'] == length)['first_model_step']['pointer_accuracy_final'],
                **{('pooled_' + unit + '_' + key): value
                   for unit, prefix in (('algorithm_state', 'state'), ('predecessor_vs_hint', 'hint'), ('predecessor_vs_final', 'final'))
                   for key, value in pooled(parsed, length, prefix).items()},
                'checkpoint_sha256': metrics['checkpoint_sha256_after'],
            })
            for unit, prefix in (('algorithm_state', 'state'), ('predecessor_vs_hint', 'hint'), ('predecessor_vs_final', 'final')):
                stats = pooled(parsed, length, prefix)
                recovery_rows.append({'protocol': name, 'n': length, 'unit': unit, 'window': 'loops_1_to_n_minus_1', **stats})
            lost = samples['hint_recovered_then_lost'].sum()
            recovered = samples['hint_recovered'].sum()
            recovery_rows.append({
                'protocol': name, 'n': length, 'unit': 'predecessor_vs_hint_redegradation',
                'window': 'among hint-aligned recoveries whose next loop is still inside the main budget',
                'EC': int(recovered), 'CE': int(lost), 'EE': '', 'CC': '', 'prev_error': int(recovered), 'prev_correct': '',
                'recovery_rate': 'NA', 'regression_rate': 'NA',
                'redegradation_rate': rate(int(lost), int(recovered)),
            })
        # paired comparisons filled after all protocols load their sample arrays
        metrics_ok = metrics['checkpoint_sha256_before'] == metrics['checkpoint_sha256_after'] and metrics['training_performed'] is False
        if not metrics_ok:
            raise RuntimeError(name + ' failed the no-training check')
    pairs = {
        'A1': OUT / 'A1_original_carry',
        'A2': OUT / 'A2_clrs_carry',
        'A3': OUT / 'A3_original_reset',
        'A4': OUT / 'A4_clrs_reset',
    }
    for length in LENGTHS:
        a1 = np.load(pairs['A1'] / ('trajectories_n%d.npz' % length))
        a3 = np.load(pairs['A3'] / ('trajectories_n%d.npz' % length))
        a2 = np.load(pairs['A2'] / ('trajectories_n%d.npz' % length))
        a4 = np.load(pairs['A4'] / ('trajectories_n%d.npz' % length))
        for field in ('parent', 'i', 'j'):
            if not np.array_equal(a1[field][:2], a3[field][:2]):
                raise RuntimeError('A1/A3 diverged at loop 0-1 for n=%d field %s' % (length, field))
            if not np.array_equal(a2[field][:2], a4[field][:2]):
                raise RuntimeError('A2/A4 diverged at loop 0-1 for n=%d field %s' % (length, field))
        keys = np.load(test_path(length))['key']
        clusters = cluster_ids(keys)
        bundle = {tag: np.load(pairs[tag] / ('samples_n%d.npz' % length)) for tag in pairs}
        comparisons = (('A2', 'A1'), ('A4', 'A3'), ('A3', 'A1'), ('A4', 'A2'))
        bootstrap[str(length)] = {}
        for left, right in comparisons:
            bootstrap[str(length)]['%s_minus_%s' % (left, right)] = {
                'predecessor_pointer_accuracy': bootstrap_difference(
                    bundle[left]['pointer_final'] / length, bundle[right]['pointer_final'] / length, clusters, 20261124),
                'exact_sequence_accuracy': bootstrap_difference(
                    bundle[left]['exact'], bundle[right]['exact'], clusters, 20261125),
                'sorting_success_rate': bootstrap_difference(
                    bundle[left]['sorted'], bundle[right]['sorted'], clusters, 20261126),
                'hint_recovery_pooled': bootstrap_ratio_difference(bundle[left], bundle[right], clusters, 'hint'),
                'final_pointer_recovery_pooled': bootstrap_ratio_difference(bundle[left], bundle[right], clusters, 'final'),
                'state_recovery_pooled': bootstrap_ratio_difference(bundle[left], bundle[right], clusters, 'state'),
            }
    divergence = {}
    for length in LENGTHS:
        a1 = np.load(pairs['A1'] / ('trajectories_n%d.npz' % length))['parent']
        a3 = np.load(pairs['A3'] / ('trajectories_n%d.npz' % length))['parent']
        a2 = np.load(pairs['A2'] / ('trajectories_n%d.npz' % length))['parent']
        a4 = np.load(pairs['A4'] / ('trajectories_n%d.npz' % length))['parent']
        divergence['n%d' % length] = {
            'A3_minus_A1_parent_mismatches_from_loop2': int((a1[2:] != a3[2:]).sum()),
            'A4_minus_A2_parent_mismatches_from_loop2': int((a2[2:] != a4[2:]).sum()),
        }
    write_csv(OUT / 'comparison_summary.csv', stringify(summary_rows))
    write_csv(OUT / 'error_recovery.csv', stringify(recovery_rows))
    (OUT / 'bootstrap_differences.json').write_text(json.dumps(bootstrap, indent=2))
    hashes = [json.loads((pairs[tag] / 'metrics.json').read_text())['checkpoint_sha256_after'] for tag in pairs]
    if len(set(hashes)) != 1 or hashes[0] != sha256_file(CKPT):
        raise RuntimeError('checkpoint hash is not identical across protocols')
    plot_curves(curves, tags)
    reproducibility = {
        'checkpoint': str(CKPT),
        'checkpoint_sha256': hashes[0],
        'checkpoint_unchanged_after_all_protocols': True,
        'training_performed': False,
        'optimizer_steps': 0,
        'teacher_forcing': False,
        'shared_test_seed': TEST_SEED,
        'shared_test_count': TEST_COUNT,
        'protocols_completed': list(pairs),
        'hidden_effect_parent_mismatches': divergence,
        'torch': torch.__version__,
        'numpy': np.__version__,
    }
    (OUT / 'reproducibility.json').write_text(json.dumps(reproducibility, indent=2))
    print('ANALYZE_PASS', flush=True)
    return summary_rows, bootstrap


def bootstrap_ratio_difference(left, right, clusters, prefix, repeats=2000):
    rng = np.random.default_rng(20261127 + sum(map(ord, prefix)))
    def statistic(index, bundle):
        errors = bundle[prefix + '_E'][index].sum()
        if errors == 0:
            return None
        return bundle[prefix + '_EC'][index].sum() / errors
    base_index = np.arange(left[prefix + '_E'].shape[0])
    observed_left = statistic(base_index, left)
    observed_right = statistic(base_index, right)
    observed = None if observed_left is None or observed_right is None else float(observed_left - observed_right)
    draws = []
    for _ in range(repeats):
        chosen = rng.integers(0, len(clusters), len(clusters))
        index = np.concatenate([clusters[item] for item in chosen])
        value_left = statistic(index, left)
        value_right = statistic(index, right)
        if value_left is None or value_right is None:
            continue
        draws.append(value_left - value_right)
    if not draws or observed is None:
        return {'estimate': observed, 'ci95_low': None, 'ci95_high': None, 'repeats': 0}
    low, high = np.quantile(np.asarray(draws), [0.025, 0.975])
    return {'estimate': observed, 'ci95_low': float(low), 'ci95_high': float(high), 'repeats': len(draws),
            'clusters': len(clusters)}


def stringify(rows):
    out = []
    for row in rows:
        item = {}
        for key, value in row.items():
            item[key] = 'NA' if value is None else value
        out.append(item)
    return out


def plot_curves(curves, tags):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'A1': '#0072B2', 'A2': '#E69F00', 'A3': '#009E73', 'A4': '#CC79A7'}
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharey='row')
    for column, length in enumerate(LENGTHS):
        for tag in tags:
            rows = [row for row in curves[tag] if row['n'] == length]
            loops = [row['loop'] for row in rows]
            axes[0, column].plot(loops, [row['pointer_accuracy_final'] for row in rows], color=colors[tag], label=tag)
            axes[1, column].plot(loops, [row['pointer_accuracy_hint'] for row in rows], color=colors[tag], label=tag)
        for axis in (axes[0, column], axes[1, column]):
            axis.axvline(length - 1, color='gray', linestyle='--', linewidth=1)
            axis.set_title('n=%d' % length)
            axis.set_xlabel('Loop')
            axis.set_ylim(0, 1)
            axis.legend(fontsize=8)
    axes[0, 0].set_ylabel('Predecessor accuracy vs final target')
    axes[1, 0].set_ylabel('Predecessor accuracy vs aligned hint')
    fig.tight_layout()
    fig.savefig(OUT / 'accuracy_comparison.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharey='row')
    for column, length in enumerate(LENGTHS):
        for tag in tags:
            rows = [row for row in curves[tag] if row['n'] == length and row['loop'] > 0]
            loops = [row['loop'] for row in rows]
            axes[0, column].plot(loops, [0 if row['hint_recovery_rate'] is None else row['hint_recovery_rate'] for row in rows], color=colors[tag], label=tag)
            axes[1, column].plot(loops, [0 if row['hint_regression_rate'] is None else row['hint_regression_rate'] for row in rows], color=colors[tag], label=tag)
        for axis in (axes[0, column], axes[1, column]):
            axis.axvline(length - 1, color='gray', linestyle='--', linewidth=1)
            axis.set_title('n=%d' % length)
            axis.set_xlabel('Loop')
            axis.set_ylim(0, 1)
            axis.legend(fontsize=8)
    axes[0, 0].set_ylabel('Recovery rate vs aligned hint')
    axes[1, 0].set_ylabel('Regression rate vs aligned hint')
    fig.tight_layout()
    fig.savefig(OUT / 'recovery_comparison.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', required=True, choices=('build', 'smoke', 'run', 'analyze'))
    parser.add_argument('--init_mode', choices=('original', 'clrs'))
    parser.add_argument('--hidden_mode', choices=('carry', 'reset'))
    parser.add_argument('--tag', choices=('A1', 'A2', 'A3', 'A4'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    if args.stage == 'build':
        build_test_set()
    elif args.stage == 'smoke':
        build_test_set()
        smoke(args.device)
    elif args.stage == 'run':
        if not args.init_mode or not args.hidden_mode or not args.tag:
            raise SystemExit('run requires --init_mode --hidden_mode --tag')
        build_test_set()
        run_protocol(args.init_mode, args.hidden_mode, args.device, args.limit, args.tag)
    elif args.stage == 'analyze':
        analyze()


if __name__ == '__main__':
    main()
