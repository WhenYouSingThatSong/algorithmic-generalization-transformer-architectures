"""Frozen C: recurrent hidden-state interventions and a held-out linear readout."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from stage1_codebook_eval import write_csv
from stage1_data import collate
from stage1_eval import array, observation, rate

PERMUTATION_SEED = 140041
MODES = ("clean", "zero", "within_graph", "cross_graph")


def donor_indices(sizes, mode, step):
    """Permute the packed valid nodes, independently of inference batch size."""
    rng = np.random.default_rng([PERMUTATION_SEED, step])
    offsets = np.cumsum([0, *sizes])
    blocks = [rng.permutation(np.arange(lo, hi)) for lo, hi in zip(offsets[:-1], offsets[1:])]
    if mode == "within_graph":
        return np.concatenate(blocks)
    if mode != "cross_graph" or 2 * max(sizes) > offsets[-1]:
        raise ValueError("Cross-graph permutation requires every graph to occupy at most half the nodes")
    # A cyclic shift by the longest block cannot return a node to its own block.
    order = np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])
    donors = np.empty_like(order)
    donors[order] = np.roll(order, max(sizes))
    return donors


def intervene(states, batches, sizes, mode, step):
    if mode == "zero":
        return [(d, r, torch.zeros_like(h)) for d, r, h in states]
    packed = torch.cat([state[2][batch.inputs.valid] for state, batch in zip(states, batches)])
    if mode == "mean":
        shuffled = packed.mean(0, keepdim=True).expand_as(packed)
    else:
        index = torch.as_tensor(donor_indices(sizes, mode, step), device=packed.device)
        shuffled = packed.index_select(0, index)
    replacements = []
    offset = 0
    for (d, r, h), batch in zip(states, batches):
        count = sum(sizes[offset:offset + len(batch.depth)])
        changed = torch.zeros_like(h)
        changed[batch.inputs.valid] = shuffled[:count]
        replacements.append((d, r, changed))
        shuffled = shuffled[count:]
        offset += len(batch.depth)
    return replacements


def fit_linear_readout(model, val, device, batch_size):
    """One intercept plus h_t, calibrated on val_id only. No gradient or model update."""
    features, targets = [], []
    for batch in DataLoader(val, batch_size=batch_size, collate_fn=collate):
        batch = batch.to(device)
        valid = batch.inputs.valid & ~batch.inputs.source
        for t, output in enumerate(model.rollout(batch.inputs, int(batch.depth.max())), 1):
            truth, reachable, _ = batch.target(t)
            mask = valid & reachable & (batch.depth >= t)[:, None]
            features.append(array(output.state[2][mask]))
            targets.append(array(truth[mask]))
    y = np.concatenate(targets).astype(np.float64)
    design = np.ones((len(y), model.config.d_model + 1), dtype=np.float64)
    design[:, :-1] = np.concatenate(features)
    coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    return torch.as_tensor(coef, device=device), len(y), int(rank)


def score_split(model, data, split, device, batch_size, coef, *, modes=MODES):
    # Advance the whole split one round at a time so every exchanged vector has
    # the same time index. Graphs past their own H may donate, but are not scored.
    batches = [b.to(device) for b in DataLoader(data, batch_size=batch_size, collate_fn=collate)]
    sizes = [n for b in batches for n in array(b.inputs.valid.sum(1)).tolist()]
    depths = np.concatenate([array(b.depth) for b in batches])
    max_depth = int(depths.max())
    counts = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    stats = defaultdict(lambda: np.zeros(6, dtype=np.float64))
    for mode in modes:
        states = [model.initial_state(b.inputs) for b in batches]
        for t in range(1, max_depth + 1):
            for i, batch in enumerate(batches):
                x = batch.inputs
                output = model.step(x, states[i])
                states[i] = output.state
                valid = x.valid & ~x.source & (batch.depth >= t)[:, None]
                obs = observation(output, batch.target(t), array(valid))
                eligible = obs["finite"]
                hit = obs["exact"][eligible]
                legal = obs["pred_ok"][eligible]
                groups = {"all": slice(None), f"t{t}": slice(None),
                          "terminal": np.broadcast_to(array(batch.depth)[:, None] == t, eligible.shape)[eligible]}
                if t > 1:
                    groups["t>=2"] = slice(None)
                if mode == "clean":
                    prediction = array(output.state[2].double() @ coef[:-1] + coef[-1])[eligible]
                    truth = obs["d"][eligible].astype(np.float64)
                for scope, select in groups.items():
                    counts[mode, scope] += (hit[select].size, hit[select].sum(), legal[select].sum())
                    if mode == "clean":
                        y, p = truth[select], prediction[select]
                        err = p - y
                        stats[scope] += (len(y), y.sum(), y @ y, np.abs(err).sum(), err @ err,
                                         (np.rint(p) == y).sum())

            if t < max_depth and mode != "clean":
                states = intervene(states, batches, sizes, mode, t)

    ablation, decoding = [], []
    for (mode, scope), values in counts.items():
        n, hit, legal = values.tolist()
        clean_n, clean_hit, clean_legal = counts["clean", scope].tolist()
        if n != clean_n:
            raise ValueError("paired hidden-state ablation denominator changed")
        graph_count = len(data)
        if scope.startswith("t") and scope[1:].isdigit():
            graph_count = int((depths >= int(scope[1:])).sum())
        ablation.append(dict(split=split, mode=mode, scope=scope, graphs=graph_count,
                             permutation_seed=PERMUTATION_SEED, node_rounds=n, distance_hits=hit,
                             predecessor_hits=legal, distance_accuracy=rate(hit, n),
                             legal_predecessor=rate(legal, n), clean_distance_hits=clean_hit,
                             clean_predecessor_hits=clean_legal, delta_distance=rate(hit-clean_hit, n),
                             delta_legal_predecessor=rate(legal-clean_legal, n)))
    for scope, values in stats.items():
        n, total, total2, absolute, squared, hits = values.tolist()
        sst = total2 - total**2/n if n else 0
        decoding.append(dict(split=split, scope=scope, node_rounds=int(n), rounded_hits=int(hits),
                             abs_error_sum=absolute, squared_error_sum=squared, target_sst=sst,
                             mae=rate(absolute, n), rmse=np.sqrt(squared/n) if n else None,
                             r2=1-squared/sst if sst > 0 else None, rounded_accuracy=rate(hits, n)))
    return ablation, decoding


@torch.inference_mode()
def run_hidden(model, val, test, deep, device, batch_size, out, *, include_mean=False):
    """Evaluate C-cls on held-out graphs. All valid h slots, including source, are intervened on."""
    if model.config.arm != "C" or not model.uses_codebook:
        raise ValueError("hidden intervention requires C-cls with the codebook")
    graph_ids = [ex.seed for data in (val, test, deep) for ex in data]
    if len(set(graph_ids)) != len(graph_ids):
        raise ValueError("linear calibration and evaluation require disjoint graph seeds")
    model.eval()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    coef, calibration_n, rank = fit_linear_readout(model, val, device, batch_size)
    ablations, decoding = [], []
    for data, name in ((test, "test_id"), (deep, "depth20")):
        modes = (*MODES, "mean") if include_mean else MODES
        rows, probe = score_split(model, data, name, device, batch_size, coef, modes=modes)
        ablations.extend(rows)
        for row in probe:
            row.update(calibration_split="val_id", calibration_graphs=len(val),
                       calibration_node_rounds=calibration_n, design_rank=rank, columns=coef.numel())
        decoding.extend(probe)
    write_csv(out / "hidden-ablation.csv", ablations, [])
    write_csv(out / "hidden-decoding.csv", decoding, [])
    return ablations, decoding
