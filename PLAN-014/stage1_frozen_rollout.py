"""Frozen, unperturbed trajectories with matched teacher-forced and free-run counts.

The primary accuracy uses integer distance on true reachable non-source nodes,
whether or not reach was predicted correctly. Joint correctness also checks reach.
The three reachable buckets are exhaustive: 'settled' means unchanged for this
transition, not necessarily equal to the final distance. 'held_final' is its
subset already at the final distance. The miscorrection denominator is a
previously joint-correct reachable node whose true distance stays unchanged.

A natural error is a node's first joint mismatch. Recovery means joint agreement
with the then-current truth. Return to agreement following a target change is
recorded separately. Extra steps are outside the ordinary 1..H denominators.
"""

from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from stage1_codebook_eval import write_csv
from stage1_data import collate
from stage1_eval import ERROR_CLASSES, array, classify, observation, rate, with_fields


def accumulate(counts, mask, free, forced, opportunities):
    truth = free["r"]
    finite = mask & truth
    unique = finite & (free["multiplicity"] == 1)
    available = mask & opportunities
    counts.update(valid_nodes=int(mask.sum()), distance_nodes=int(finite.sum()),
                  true_unreached=int((mask & ~truth).sum()), unique_nodes=int(unique.sum()),
                  fr_miscorrection_opportunities=int(available.sum()),
                  fr_miscorrections=int((available & ~free["joint"]).sum()))
    for prefix, obs in (("fr", free), ("tf", forced)):
        counts[prefix + "_hits"] += int((finite & obs["exact"]).sum())
        counts[prefix + "_joint_hits"] += int((mask & obs["joint"]).sum())
        counts[prefix + "_pred_hits"] += int((finite & obs["pred_ok"]).sum())
        counts[prefix + "_unique_pred_hits"] += int((unique & obs["pred_ok"]).sum())
        counts[prefix + "_false_reach"] += int((mask & ~truth & obs["reached"]).sum())
        counts[prefix + "_false_unreach"] += int((finite & ~obs["reached"]).sum())


def measurement(key, counts):
    axis, index, bucket = key
    n = counts["distance_nodes"]
    row = dict(axis=axis, index=index, bucket=bucket, **counts)
    for prefix in ("fr", "tf"):
        row[prefix + "_accuracy"] = rate(counts[prefix + "_hits"], n)
        row[prefix + "_joint_accuracy"] = rate(counts[prefix + "_joint_hits"], counts["valid_nodes"])
        row[prefix + "_pred_legal"] = rate(counts[prefix + "_pred_hits"], n)
        row[prefix + "_unique_pred_legal"] = rate(counts[prefix + "_unique_pred_hits"], counts["unique_nodes"])
        row[prefix + "_false_reach_rate"] = rate(counts[prefix + "_false_reach"], counts["true_unreached"])
        row[prefix + "_false_unreach_rate"] = rate(counts[prefix + "_false_unreach"], n)
    row["tf_minus_fr"] = rate(counts["tf_hits"] - counts["fr_hits"], n)
    row["fr_miscorrection_rate"] = rate(counts["fr_miscorrections"], counts["fr_miscorrection_opportunities"])
    return row


def collect_batch(model, examples, device, extra, totals, *, record=None):
    batch = collate(examples).to(device)
    x = batch.inputs
    valid = array(x.valid & ~x.source)
    depths = array(batch.depth)
    max_h = int(depths.max())
    final_d = array(batch.target(max_h)[0])
    free_state = forced_state = model.initial_state(x)
    previous_correct = np.zeros_like(valid)
    history = []
    for t in range(1, max_h + extra + 1):
        previous = batch.target(t - 1)
        target = batch.target(t)
        free_out = model.step(x, free_state)
        forced_out = model.step(x, with_fields(forced_state, previous, model))
        free_state, forced_state = free_out.state, forced_out.state
        free = observation(free_out, target, valid)
        forced = observation(forced_out, target, valid)
        if record is not None:
            record(examples, t, extra, free, forced, free_out, forced_out)
        prev_d, prev_r = map(array, previous[:2])
        unchanged = prev_r & free["r"] & (prev_d == free["d"])
        opportunities = previous_correct & unchanged
        if t <= max_h:
            active = valid & (depths >= t)[:, None]
            groups = dict(all=active, newly_reached=active & free["r"] & ~prev_r,
                          revised=active & prev_r & free["r"] & (prev_d > free["d"]),
                          settled=active & unchanged,
                          held_final=active & unchanged & (final_d == free["d"]))
            for name, mask in groups.items():
                accumulate(totals["round", t, name], mask, free, forced, opportunities)
            if (depths == t).any():
                accumulate(totals["terminal", "H", "all"], valid & (depths == t)[:, None],
                           free, forced, opportunities)
        for k in np.unique(t - depths):
            if 1 <= k <= extra:
                accumulate(totals["extra", int(k), "all"], valid & (depths + k == t)[:, None],
                           free, forced, opportunities)
        previous_correct = free["joint"]
        kinds = np.zeros_like(valid, dtype=np.uint8)
        directions = classify(free, final_d)
        for i, name in enumerate(ERROR_CLASSES, 1):
            kinds[directions[name]] = i
        history.append((free["guessed"], free["reached"], free["joint"], kinds))
    return tuple(np.stack(values, axis=1) for values in zip(*history))


def terminal_error(ex, node, guesses, reaches):
    incoming = [[int(u), int(w)] for u, w in zip(ex.neighbors[node], ex.weights[node]) if u >= 0]
    h = ex.depth
    return dict(graph_seed=ex.seed, node=int(node), base=ex.base, source=ex.source, round=h,
                true_distance=int(ex.distance[h, node]), true_reach=int(ex.distance[h, node] >= 0),
                predicted_distance=int(guesses[h-1, node]), predicted_reach=int(reaches[h-1, node]),
                incoming_json=json.dumps(incoming),
                truth_t1_to_H_json=json.dumps(ex.distance[1:, node].astype(int).tolist()),
                distance_t1_to_H_json=json.dumps(guesses[:h, node].astype(int).tolist()),
                reach_t1_to_H_json=json.dumps(reaches[:h, node].astype(int).tolist()))


def inspect_graph(ex, trace, extra, events, terminal):
    """Keep follow-up windows graph-relative. Blank recovery lag means right-censored."""
    h = ex.depth
    stop = h + extra
    guesses, reaches, correct, kinds = (values[:stop, :len(ex.neighbors)] for values in trace)
    wrong = ~correct
    wrong[:, ex.source] = False
    for node in np.flatnonzero(wrong[h-1]):
        terminal.append(terminal_error(ex, node, guesses, reaches))
    if not wrong.any():
        return
    graph_first = int(np.argmax(wrong.any(axis=1))) + 1
    for node in np.flatnonzero(wrong.any(axis=0)):
        t = int(np.argmax(wrong[:, node])) + 1
        kind = int(kinds[t-1, node])
        if not kind:
            raise ValueError("unclassified first error")
        truth = int(ex.distance[min(t, h), node])
        final = int(ex.distance[h, node])
        predicted = int(guesses[t-1, node])
        reached = bool(reaches[t-1, node])
        returns = np.flatnonzero(correct[t:, node])
        recovered_at = t + 1 + int(returns[0]) if returns.size else None
        recovered_truth = int(ex.distance[min(recovered_at, h), node]) if recovered_at else None
        delta = predicted - truth if truth >= 0 and reached else None
        events.append(dict(graph_seed=ex.seed, node=int(node), base=ex.base, H=h, round=t,
                           graph_first_round=graph_first, at_graph_first=int(t == graph_first),
                           phase="through_H" if t <= h else "post_H",
                           direction=ERROR_CLASSES[kind-1], truth=truth if truth >= 0 else None,
                           final=final if final >= 0 else None, predicted=predicted, reach=int(reached),
                           delta=delta, abs_delta=abs(delta) if delta is not None else None,
                           delta_final=predicted-final if reached and final >= 0 else None,
                           followup=stop-t, recovered_at=recovered_at,
                           recovery_lag=recovered_at-t if recovered_at else None,
                           recovered_same_target=int(recovered_truth == truth) if recovered_at else None,
                           recovered_by_H=int(recovered_at is not None and recovered_at <= h) if t <= h else None,
                           correct_at_H=int(correct[h-1, node]) if t <= h else None,
                           correct_at_end=int(correct[-1, node]),
                           relapsed=int(wrong[recovered_at:, node].any()) if recovered_at else None))


def recovery_rows(events, extra):
    totals = defaultdict(Counter)
    for event in events:
        for direction in ("all", event["direction"]):
            c = totals[event["phase"], direction]
            c.update(first_errors=1, at_graph_first=event["at_graph_first"],
                     observed_followup=int(event["followup"] > 0),
                     recovered=int(event["recovered_at"] is not None),
                     recovered_same_target=event["recovered_same_target"] or 0,
                     relapsed=event["relapsed"] or 0, correct_at_end=event["correct_at_end"])
            if event["phase"] == "through_H":
                c.update(observed_to_H=int(event["round"] < event["H"]),
                         recovered_by_H=event["recovered_by_H"], correct_at_H=event["correct_at_H"])
    for phase in (("through_H", "post_H") if extra else ("through_H",)):
        for direction in ("all", *ERROR_CLASSES):
            c = totals[phase, direction]
            row = dict(phase=phase, direction=direction, first_errors=c["first_errors"],
                       at_graph_first=c["at_graph_first"], observed_followup=c["observed_followup"],
                       recovered=c["recovered"], recovery_rate=rate(c["recovered"], c["observed_followup"]),
                       recovered_same_target=c["recovered_same_target"], relapsed=c["relapsed"],
                       correct_at_end=c["correct_at_end"])
            if phase == "through_H":
                row.update(observed_to_H=c["observed_to_H"], recovered_by_H=c["recovered_by_H"],
                           recovery_rate_to_H=rate(c["recovered_by_H"], c["observed_to_H"]),
                           correct_at_H=c["correct_at_H"])
            yield row


@torch.inference_mode()
def run_rollout(model, data, device, batch_size, out):
    """Write one split. Use graph seed + zero-based node to compare checkpoint errors."""
    model.eval()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    extra = 50 if data.split in ("test_id", "depth20") else 0
    totals = defaultdict(Counter)
    events, terminal = [], []
    for start in range(0, len(data), batch_size):
        examples = data[start:start + batch_size]
        history = collect_batch(model, examples, device, extra, totals)
        for ex, trace in zip(examples, zip(*history), strict=True):
            inspect_graph(ex, trace, extra, events, terminal)
    for (axis, index, bucket), c in list(totals.items()):
        if axis == "round":
            totals["overall", "all", bucket].update(c)
    rows = [measurement(key, counts) for key, counts in sorted(totals.items())]
    summary = {r["axis"]: r for r in rows if r["axis"] in ("overall", "terminal") and r["bucket"] == "all"}
    if len(terminal) != summary["terminal"]["valid_nodes"] - summary["terminal"]["fr_joint_hits"]:
        raise ValueError("terminal mismatch export has wrong denominator")
    write_csv(out / "rollout.csv", rows, [])
    # A zero-error split must still be readable with the same columns as other runs.
    write_csv(out / "natural_errors.csv", events, [
        "graph_seed", "node", "base", "H", "round", "graph_first_round", "at_graph_first", "phase",
        "direction", "truth", "final", "predicted", "reach", "delta", "abs_delta", "delta_final",
        "followup", "recovered_at", "recovery_lag", "recovered_same_target", "recovered_by_H",
        "correct_at_H", "correct_at_end", "relapsed"])
    write_csv(out / "terminal_errors.csv", terminal, [
        "graph_seed", "node", "base", "source", "round", "true_distance", "true_reach",
        "predicted_distance", "predicted_reach", "incoming_json", "truth_t1_to_H_json",
        "distance_t1_to_H_json", "reach_t1_to_H_json"])
    write_csv(out / "recovery.csv", list(recovery_rows(events, extra)), [])
    return summary
