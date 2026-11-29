"""Metric definitions copied from the A1–A4 evaluator.

The chain decoder rejects malformed predecessor pointers. It does not repair
them. Element accuracy conditioned on a valid chain is NA when no chain is valid.
"""
import numpy as np


def order_from_predecessor(predecessor):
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


def transition_counts(previous, current):
    error_to_correct = int((~previous & current).sum())
    correct_to_error = int((previous & ~current).sum())
    error_to_error = int((~previous & ~current).sum())
    correct_to_correct = int((previous & current).sum())
    return error_to_correct, correct_to_error, error_to_error, correct_to_correct, int((~previous).sum()), int(previous.sum())


def rate(numerator, denominator):
    if denominator == 0:
        return None
    return numerator / denominator


def evaluate_batch(parent, eye, jay, key, hint_pred, hint_i, hint_j):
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
        counts = dict(
            graphs=batch, nodes=key.size,
            pointer_final=int(node_final[loop].sum()), pointer_hint=int(node_hint[loop].sum()),
            element=int(element.sum()), exact=int(exact.sum()), sorted=int(sorted_ok.sum()), valid=int(valid.sum()),
            state_exact=int(state_exact[loop].sum()), i_correct=int(i_ok[loop].sum()), j_correct=int(j_ok[loop].sum()),
        )
        if loop:
            for prefix, prev, cur in (
                ('state', state_exact[loop - 1], state_exact[loop]),
                ('hint', node_hint[loop - 1], node_hint[loop]),
                ('i', i_ok[loop - 1], i_ok[loop]),
                ('j', j_ok[loop - 1], j_ok[loop]),
            ):
                ec, ce, ee, cc, errors, corrects = transition_counts(prev, cur)
                counts.update({
                    prefix + '_EC': ec, prefix + '_CE': ce, prefix + '_EE': ee, prefix + '_CC': cc,
                    prefix + '_E': errors, prefix + '_C': corrects,
                })
        rows.append(counts)
    primary = length - 1
    order, valid = order_from_predecessor(parent[primary])
    values = np.take_along_axis(key, np.maximum(order, 0), axis=1)
    main = slice(0, length - 1)
    sample = {
        'valid': valid.astype(np.int8),
        'exact': (valid & (order == target).all(1)).astype(np.int8),
        'sorted': (valid & (np.diff(values, axis=1) >= 0).all(1)).astype(np.int8),
        'element': ((values == target_values) & valid[:, None]).sum(1).astype(np.int32),
        'state_exact': state_exact[primary].astype(np.int8),
        'pointer_final': node_final[primary].sum(1).astype(np.int32),
        'pointer_hint': node_hint[primary].sum(1).astype(np.int32),
    }
    sample['state_EC'] = (~state_exact[main] & state_exact[1:length]).sum(0).astype(np.int32)
    sample['state_E'] = (~state_exact[main]).sum(0).astype(np.int32)
    sample['state_CE'] = (state_exact[main] & ~state_exact[1:length]).sum(0).astype(np.int32)
    sample['state_C'] = state_exact[main].sum(0).astype(np.int32)
    sample['state_EE'] = (~state_exact[main] & ~state_exact[1:length]).sum(0).astype(np.int32)
    sample['state_CC'] = (state_exact[main] & state_exact[1:length]).sum(0).astype(np.int32)
    sample['hint_EC'] = (~node_hint[main] & node_hint[1:length]).sum((0, 2)).astype(np.int32)
    sample['hint_E'] = (~node_hint[main]).sum((0, 2)).astype(np.int32)
    sample['hint_CE'] = (node_hint[main] & ~node_hint[1:length]).sum((0, 2)).astype(np.int32)
    sample['hint_C'] = node_hint[main].sum((0, 2)).astype(np.int32)
    sample['hint_EE'] = (~node_hint[main] & ~node_hint[1:length]).sum((0, 2)).astype(np.int32)
    sample['hint_CC'] = (node_hint[main] & node_hint[1:length]).sum((0, 2)).astype(np.int32)
    return rows, sample


def loop_row(length, loop, counts):
    row = {
        'n': length,
        'loop': loop,
        'pointer_accuracy_final': rate(counts['pointer_final'], counts['nodes']),
        'pointer_accuracy_hint': rate(counts['pointer_hint'], counts['nodes']),
        'valid_complete_chain_rate': rate(counts['valid'], counts['graphs']),
        'element_position_accuracy_given_valid_chain': rate(counts['element'], counts['valid'] * length),
        'exact_sequence_accuracy': rate(counts['exact'], counts['graphs']),
        'sorting_success_rate': rate(counts['sorted'], counts['graphs']),
        'algorithm_state_exact_rate': rate(counts['state_exact'], counts['graphs']),
        'i_accuracy': rate(counts['i_correct'], counts['graphs']),
        'j_accuracy': rate(counts['j_correct'], counts['graphs']),
        'graphs': counts['graphs'],
        'valid_graphs': counts['valid'],
    }
    if loop:
        for prefix in ('state', 'hint', 'i', 'j'):
            row[prefix + '_recovery'] = rate(counts[prefix + '_EC'], counts[prefix + '_E'])
            row[prefix + '_regression'] = rate(counts[prefix + '_CE'], counts[prefix + '_C'])
            row[prefix + '_persistence'] = rate(counts[prefix + '_EE'], counts[prefix + '_E'])
            row[prefix + '_stability'] = rate(counts[prefix + '_CC'], counts[prefix + '_C'])
    return row
