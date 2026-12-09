"""Offline stage-1 diagnostics. Training and checkpoint selection do not import this CLI."""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from stage1_model import distance_decision

TEST_SPLITS = ("test_id", "depth12", "depth16", "depth20", "width", "shift", "sparse")
ERROR_CLASSES = ("below_final", "ahead_within_bounds", "above_current",
                 "ghost_reachable", "missed_reachable")


def array(value):
    return value.detach().cpu().numpy()


def rate(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def fraction_bucket(x):
    if x < .25:
        return "[0,.25)"
    if x < .50:
        return "[.25,.50)"
    if x < .75:
        return "[.50,.75)"
    return "[.75,1]"


def observation(output, target, valid):
    d, r, parents = map(array, target)
    guessed = array(distance_decision(output))
    continuous = array(output.distance)
    reached = array(output.reach_logit >= 0)
    index = array(output.pred_logits.argmax(dim=-1))
    pred_ok = np.take_along_axis(parents, index[..., None], axis=-1)[..., 0]
    return dict(d=d, r=r, guessed=guessed, reached=reached,
                exact=guessed == d, absolute_error=np.abs(guessed - d),
                continuous_rounded_exact=np.rint(continuous) == d,
                continuous_absolute_error=np.abs(continuous - d), finite=valid & r, valid=valid,
                joint=(r == reached) & (~r | (guessed == d)),
                pred_ok=pred_ok, multiplicity=parents.sum(axis=-1))


def collect(counter, obs, graphs, node_mask=None):
    valid = obs["valid"] & graphs[:, None]
    if node_mask is not None:
        valid = valid & node_mask
    finite = valid & obs["r"]
    wrong = finite & ~obs["exact"]
    has_target = finite.any(axis=1)
    unique = finite & (obs["multiplicity"] == 1)
    counter.update(distance_hits=int((finite & obs["exact"]).sum()),
                   distance_nodes=int(finite.sum()), pred_hits=int((finite & obs["pred_ok"]).sum()),
                   continuous_rounded_hits=int((finite & obs["continuous_rounded_exact"]).sum()),
                   continuous_abs_error_sum=float(obs["continuous_absolute_error"][finite].sum(dtype=np.float64)),
                   unique_pred_hits=int((unique & obs["pred_ok"]).sum()), unique_nodes=int(unique.sum()),
                   graphs=int(has_target.sum()), wrong_nodes=int(wrong.sum()),
                   exact_graphs=int((has_target & ~wrong.any(axis=1)).sum()),
                   joint_hits=int((valid & obs["joint"]).sum()), valid_nodes=int(valid.sum()))
    for k in (1, 2, 5):
        counter[f"within_{k}_hits"] += int((finite & (obs["absolute_error"] <= k)).sum())


def scores(counter):
    return dict(counts=dict(counter), exact_distance=rate(counter["distance_hits"], counter["distance_nodes"]),
                continuous_rounded_accuracy=rate(counter["continuous_rounded_hits"], counter["distance_nodes"]),
                continuous_mae=rate(counter["continuous_abs_error_sum"], counter["distance_nodes"]),
                **{f"within_{k}_fraction": rate(counter[f"within_{k}_hits"], counter["distance_nodes"])
                   for k in (1, 2, 5)},
                legal_predecessor=rate(counter["pred_hits"], counter["distance_nodes"]),
                unique_legal_predecessor=rate(counter["unique_pred_hits"], counter["unique_nodes"]),
                exact_graph_distance=rate(counter["exact_graphs"], counter["graphs"]),
                mean_wrong_nodes_per_graph=rate(counter["wrong_nodes"], counter["graphs"]),
                reach_and_distance=rate(counter["joint_hits"], counter["valid_nodes"]))


def classify(obs, final_distance):
    r, got = obs["r"], obs["reached"]
    both = r & got
    return {
        "below_final": both & (obs["guessed"] < final_distance),
        "ahead_within_bounds": both & (obs["guessed"] >= final_distance) & (obs["guessed"] < obs["d"]),
        "above_current": both & (obs["guessed"] > obs["d"]),
        "ghost_reachable": ~r & got,
        "missed_reachable": r & ~got,
    }


def with_fields(state, target, model=None):
    d, r, _ = target
    encode = getattr(model, "fields_from_distance", None)
    field = encode(d, r) if encode is not None else d
    return field.to(state[0]), r.to(state[1]), state[2]


def state_at_boundary(previous, current, boundary):
    return tuple(torch.where(boundary.view((-1,) + (1,) * (a.ndim - 1)), a, b)
                 for a, b in zip(current, previous))


def hidden_report(parts):
    values = np.concatenate(parts) if parts else np.array([])
    return dict(nodes=int(values.size), mean=float(values.mean()) if values.size else None,
                p95=float(np.quantile(values, .95)) if values.size else None)


def label_probe(batch, final_d, eligible, max_distance=None):
    """Uniform eligible vertex per graph; low and high share a vertex and absolute offset."""
    seeds = array(batch.seeds)
    base = array(batch.inputs.base).reshape(-1)
    nodes = np.zeros(len(seeds), dtype=np.int64)
    changes = np.zeros(len(seeds), dtype=np.int64)
    attempted = np.zeros(len(seeds), dtype=bool)
    for i, seed in enumerate(seeds):
        rng = random.Random(f"plan014-stage1-probe/{int(seed)}")
        limits = final_d[i] - base[i] - 1
        if max_distance is not None:
            limits = np.minimum(limits, max_distance - final_d[i])
        options = np.flatnonzero(eligible[i] & (limits >= 1))
        if options.size:
            nodes[i] = rng.choice(options.tolist())
            changes[i] = rng.randint(1, int(limits[nodes[i]]))
            attempted[i] = True
    return nodes, changes, attempted


def probe_counts(model, batch, state, h_depth, initial_joint, totals, window_histogram):
    x = batch.inputs
    target = batch.target(int(h_depth.max()))
    d, r, _ = map(array, target)
    valid = array(x.valid & ~x.source)
    rows = np.arange(len(h_depth))
    codebook = getattr(model, "uses_codebook", False)
    config = getattr(model, "config", None)
    shared_codebook_protocol = getattr(config, "classification_channel", None) == "codebook"
    max_distance = config.num_distance_classes - 1 if codebook or shared_codebook_protocol else None
    nodes, changes, attempted = label_probe(batch, d, valid & r, max_distance)
    device = state[0].device
    gidx = torch.as_tensor(rows, device=device)
    vidx = torch.as_tensor(nodes, device=device)
    attempted_t = torch.as_tensor(attempted, device=device)
    saved_r = array(state[1])
    node_healthy = initial_joint[rows, nodes] & attempted
    graph_healthy = (~valid | initial_joint).all(1) & attempted
    observations = (3 * h_depth + 1) // 2
    window_histogram.update(map(int, observations[attempted]))
    # The unperturbed continuation uses the same hidden state and observation window.
    clean_next = np.zeros_like(attempted)
    clean_end = np.zeros_like(attempted)
    for name, sign in (("clean_control", 0), ("low", -1), ("high", 1)):
        acc = totals[name]
        changed = attempted.copy()
        start = state
        if sign:
            values = d[rows, nodes] + sign * changes
            new_d = state[0].clone()
            indices = (gidx[attempted_t], vidx[attempted_t])
            replacement = torch.as_tensor(values[attempted], device=device, dtype=new_d.dtype)
            if codebook:
                replacement = model.fields_from_distance(replacement)
            difference = new_d[indices] != replacement
            if codebook:
                difference = difference.any(dim=-1)
            changed[attempted] = array(difference)
            new_d[indices] = replacement
            start = (new_d, state[1], state[2])
        effective = changed & (saved_r[rows, nodes] > 0) if sign else attempted
        healthy_effective_node = node_healthy & effective
        healthy_effective_graph = graph_healthy & effective
        acc.update(graphs=len(rows), eligible=int(attempted.sum()), field_changed=int(changed.sum()) if sign else 0,
                   effective_or_control=int(effective.sum()),
                   healthy_effective_target_or_control=int(healthy_effective_node.sum()),
                   healthy_effective_graph_or_control=int(healthy_effective_graph.sum()),
                   positive_reach_gate=int((attempted & (saved_r[rows, nodes] > 0)).sum()),
                   healthy_target=int(node_healthy.sum()), healthy_graph=int(graph_healthy.sum()))
        any_restored = np.zeros_like(attempted)
        for offset in range(1, int(observations.max()) + 1):
            output = model.step(x, start)
            start = output.state
            obs = observation(output, target, valid)
            graph_ok = (obs["joint"] | ~valid).all(axis=1)
            node_ok = obs["joint"][rows, nodes]
            active = attempted & (observations >= offset)
            any_restored |= graph_ok & active
            if offset == 1:
                weights = array(output.self_attention)[rows, nodes]
                if sign:
                    acc.update(next_clean_only=int((clean_next & ~node_ok & attempted).sum()),
                               next_injected_only=int((~clean_next & node_ok & attempted).sum()))
                else:
                    clean_next = node_ok.copy()
                acc.update(next_target_ok=int((node_ok & attempted).sum()),
                           next_effective_target_ok=int((node_ok & effective).sum()),
                           next_healthy_effective_target_restored=int((node_ok & healthy_effective_node).sum()),
                           next_healthy_target_restored=int((node_ok & node_healthy).sum()),
                           next_attention_sum=float(weights[attempted].sum()))
            end = attempted & (observations == offset)
            if sign:
                acc.update(end_clean_only=int((clean_end & ~graph_ok & end).sum()),
                           end_injected_only=int((~clean_end & graph_ok & end).sum()))
            else:
                clean_end[end] = graph_ok[end]
            acc.update(end_graph_ok=int((graph_ok & end).sum()),
                       end_effective_graph_ok=int((graph_ok & end & effective).sum()),
                       end_healthy_effective_graph_restored=int((graph_ok & end & healthy_effective_graph).sum()),
                       end_healthy_graph_restored=int((graph_ok & graph_healthy & end).sum()),
                       end_target_ok=int((node_ok & end).sum()))
        acc.update(ever_graph_ok=int(any_restored.sum()))


def probe_report(acc):
    return dict(counts=dict(acc), target_next=rate(acc["next_target_ok"], acc["eligible"]),
                target_next_healthy_effective_or_control=rate(
                    acc["next_healthy_effective_target_restored"], acc["healthy_effective_target_or_control"]),
                graph_at_window_end_healthy_effective_or_control=rate(
                    acc["end_healthy_effective_graph_restored"], acc["healthy_effective_graph_or_control"]),
                target_next_effective_or_control=rate(acc["next_effective_target_ok"], acc["effective_or_control"]),
                graph_at_window_end_effective_or_control=rate(acc["end_effective_graph_ok"], acc["effective_or_control"]),
                target_next_given_initially_correct=rate(acc["next_healthy_target_restored"], acc["healthy_target"]),
                graph_at_window_end=rate(acc["end_graph_ok"], acc["eligible"]),
                graph_at_window_end_given_initially_correct=rate(acc["end_healthy_graph_restored"], acc["healthy_graph"]),
                graph_ever_in_window=rate(acc["ever_graph_ok"], acc["eligible"]),
                target_at_window_end=rate(acc["end_target_ok"], acc["eligible"]),
                target_self_attention_next=rate(acc["next_attention_sum"], acc["eligible"]))


def evaluate_batch(model, batch, stats):
    x = batch.inputs
    valid = array(x.valid & ~x.source)
    all_valid = array(x.valid)
    h_depth = array(batch.depth).astype(int)
    max_h = int(h_depth.max())
    final = batch.target(max_h)
    final_d = array(final[0])
    revision = np.asarray([fraction_bucket(v) for v in array(batch.revision_rate)])
    ties = np.asarray([fraction_bucket(v) for v in array(batch.tie_fraction)])
    state = model.initial_state(x)
    boundary_state = state
    boundary_joint = np.zeros_like(valid)
    oracle_state = state
    seen = np.zeros_like(valid)
    recovered = np.zeros_like(valid)
    graph_seen = np.zeros(len(valid), dtype=bool)
    previous = None
    phases = {"H": h_depth, "1.5H": (3 * h_depth + 1) // 2, "2H": 2 * h_depth, "3H": 3 * h_depth}
    for t in range(1, 3 * max_h + 1):
        before = state
        output = model.step(x, before)
        state = output.state
        target = batch.target(t)
        obs = observation(output, target, valid)
        terminal = observation(output, final, valid)
        active = t <= 3 * h_depth
        hidden = array(torch.linalg.vector_norm(state[2].float(), dim=-1))
        collect(stats["curves"][t], terminal, active)
        collect(stats["current_curves"][t], obs, active)
        stats["norms"][t].append(hidden[active[:, None] & all_valid])
        for phase, ticks in phases.items():
            at = t == ticks
            if at.any():
                collect(stats["checkpoints"][phase], terminal, at)
                stats["phase_norms"][phase].append(hidden[at[:, None] & all_valid])
        at_h = t == h_depth
        if at_h.any():
            boundary_joint[at_h] = terminal["joint"][at_h]
            boundary_state = state_at_boundary(boundary_state, state,
                                               torch.as_tensor(at_h, device=state[0].device))
            for axis, labels in (("revision_rate", revision), ("tie_fraction", ties)):
                for label in np.unique(labels[at_h]):
                    collect(stats["bins"][axis, label], terminal, at_h & (labels == label))
            multiplicity = terminal["multiplicity"]
            for label, selection in (("1", multiplicity == 1), ("2", multiplicity == 2),
                                     ("3+", multiplicity >= 3)):
                collect(stats["bins"]["parent_count", label], terminal, at_h, selection)

        if t <= max_h:
            last_target = batch.target(t - 1)
            field_output = model.step(x, with_fields(oracle_state, last_target, model))
            oracle_state = field_output.state
            single = model.step(x, with_fields(before, last_target, model))
            for mode, observation_ in (
                ("free_single_step", obs),
                ("field_oracle", observation(field_output, target, valid)),
                ("oracle_fields_from_free_hidden", observation(single, target, valid)),
            ):
                collect(stats["oracle"][mode], observation_, t <= h_depth)
                collect(stats["oracle_by_round"][t][mode], observation_, t <= h_depth)
                if at_h.any():
                    collect(stats["oracle_at_h"][mode], observation_, at_h)

        errors = ~obs["joint"] & valid & active[:, None]
        first_node = errors & ~seen
        first_graph = errors.any(axis=1) & ~graph_seen
        if first_node.any() or first_graph.any():
            for name, mask in classify(obs, final_d).items():
                stats["first_node"][name] += int((first_node & mask).sum())
                stats["first_graph"][name] += int((first_graph[:, None] & errors & mask).sum())
        recovered |= seen & obs["joint"] & active[:, None]
        seen |= first_node
        graph_seen |= first_graph
        if previous is not None:
            stable = valid & active[:, None] & previous["r"] & obs["r"] & (previous["d"] == obs["d"])
            opportunity = stable & previous["joint"]
            stats["transitions"].update(correct_to_wrong=int((opportunity & errors).sum()),
                                        eligible_correct=int(opportunity.sum()))
        previous = obs
    stats["transitions"].update(graphs=len(valid), first_error_graphs=int(graph_seen.sum()),
                                ever_wrong_nodes=int(seen.sum()), ever_recovered_nodes=int(recovered.sum()))
    probe_counts(model, batch, boundary_state, h_depth, boundary_joint, stats["probes"], stats["probe_windows"])


def _oracle_report(counters):
    measurements = {name: scores(acc) for name, acc in counters.items()}
    free = measurements["free_single_step"]["exact_distance"]
    for measurement in measurements.values():
        value = measurement["exact_distance"]
        measurement["single_step_error"] = 1 - value if value is not None else None
        measurement["free_error_minus_this_error"] = (
            value - free if value is not None and free is not None else None)
    return measurements


@torch.inference_mode()
def evaluate(model, batches, device):
    """All five diagnostic blocks on the supplied split; does not open other split files."""
    stats = {k: defaultdict(Counter) for k in ("curves", "current_curves", "checkpoints", "bins",
                                               "oracle", "oracle_at_h", "probes")}
    stats.update(norms=defaultdict(list), phase_norms=defaultdict(list), transitions=Counter(), probe_windows=Counter(),
                 oracle_by_round=defaultdict(lambda: defaultdict(Counter)),
                 first_node=Counter({k: 0 for k in ERROR_CLASSES}), first_graph=Counter({k: 0 for k in ERROR_CLASSES}))
    old_training = model.training
    model.to(device).eval()
    try:
        for batch in batches:
            evaluate_batch(model, batch.to(device), stats)
    finally:
        model.train(old_training)
    if not stats["transitions"]["graphs"]:
        raise ValueError("the evaluation split contains no graphs")
    curves = {k: dict(**scores(acc), hidden_norm=hidden_report(stats["norms"][k]))
              for k, acc in stats["curves"].items()}
    phases = {k: dict(**scores(acc), hidden_norm=hidden_report(stats["phase_norms"][k]))
              for k, acc in stats["checkpoints"].items()}
    bins = {axis: {name: scores(value) for (a, name), value in stats["bins"].items() if a == axis}
            for axis in ("revision_rate", "tie_fraction", "parent_count")}
    tr = stats["transitions"]
    return dict(basic=dict(at_H=phases["H"], by_bin=bins),
                rollout=dict(per_round_vs_terminal=curves,
                             per_round_vs_current={t: scores(c) for t, c in stats["current_curves"].items()},
                             graph_relative=phases),
                oracle=dict(rounds_1_to_H=_oracle_report(stats["oracle"]),
                            by_round={t: _oracle_report(c) for t, c in stats["oracle_by_round"].items()},
                            at_H=_oracle_report(stats["oracle_at_h"])),
                natural_errors=dict(first_per_node=dict(stats["first_node"]),
                                    at_first_erroneous_round_per_graph=dict(stats["first_graph"]),
                                    counts=dict(tr), false_correction_rate=rate(tr["correct_to_wrong"], tr["eligible_correct"]),
                                    on_policy_recovery_rate=rate(tr["ever_recovered_nodes"], tr["ever_wrong_nodes"])),
                trust_probe=dict(window_round_counts=dict(stats["probe_windows"]),
                                 **{k: probe_report(acc) for k, acc in stats["probes"].items()}))


DEFINITIONS = {
    "basic": "Exact distance uses classifier argmax or rounded regression output on true reachable, valid "
             "non-source nodes. Within-k uses the same decision. Continuous MAE and continuous rounded accuracy "
             "use the classifier's probability-weighted mean distance or the regression scalar. "
             "Reach-and-distance scores additionally require correct reachability. Predecessors allow all ties. "
             "Terminal graph metrics only include graphs with eligible nodes in the specified bucket.",
    "rollout": "Report both terminal and round-specific truth; each graph contributes through its own 3H. "
               "1.5H rounds upward. Hidden-state norms use all valid nodes, including the source.",
    "oracle": "Score against round-specific truth. Free-single-step is the unforced next prediction from "
              "the clean free-run boundary. Field-Oracle injects both true fields every round on the "
              "oracle-conditioned hidden trajectory. The isolated one-step intervention instead injects "
              "true fields into the untouched free-run hidden state at each separate boundary. No reference h is assumed.",
    "natural_errors": "Classify each node's first incorrect joint distance/reach state and separately all "
                      "errors tied at each graph's first erroneous round. Reach mismatches take precedence. "
                      "Ahead-within-bounds means final <= estimate < current finite truth; this tests bounds only. "
                      "Record recovery if that node later matches round-specific truth before its own 3H; "
                      "reference catch-up can contribute. False-correction denominator requires a previously "
                      "correct reached node and unchanged finite target in consecutive rounds.",
    "trust_probe": "At H take paired low/high/control continuations of the unperturbed model. Choose one "
                  "uniform eligible true non-source d*>b+1 and sample paired low/high values d*±offset. "
                  "For the shared-codebook protocol and its regression controls the offset is uniform over "
                  "1..min(d*-b-1,K-1-d*); omit sites with no positive offset. Historical scalar runs use "
                  "1..d*-b-1. "
                  "Only replace the distance field and retain predicted reach and hidden state. The clean control "
                  "uses the identical site. Joint target recovery at H+1 and whole-graph joint recovery through "
                  "H+ceil(1.5H) include denominators and initially-correct subsets. Self-attention is measured "
                  "on the first post-boundary update. Effective subsets require an actual distance-field change "
                  "and positive retained reach gate; control includes all selected sites. Null denotes an empty denominator.",
}


def write_reports(split_results, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(dict(definitions=DEFINITIONS, splits=split_results),
                                                indent=2, allow_nan=False) + "\n", encoding="utf-8")
    def fields(node, path=()):
        if isinstance(node, dict):
            for k, v in node.items():
                yield from fields(v, (*path, str(k)))
        else:
            yield (*path[:2], ".".join(path[2:]), node)
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("split", "block", "metric", "value"))
        writer.writerows(fields(split_results))


def main():
    from torch.utils.data import DataLoader
    from stage1_data import CachedGraphs, collate
    from stage1_model import ModelConfig, LoopModel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--splits", nargs="+", choices=TEST_SPLITS, default=list(TEST_SPLITS))
    args = parser.parse_args()
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = LoopModel(ModelConfig.from_checkpoint(weights["config"]))
    model.load_state_dict(weights["model"])
    results = {}
    for split in args.splits:
        loader = DataLoader(CachedGraphs(args.cache, split), batch_size=args.batch_size, collate_fn=collate)
        results[split] = evaluate(model, loader, args.device)
    write_reports(results, args.out)


if __name__ == "__main__":
    main()
