"""Replay paired Bellman-Ford C/D weights on clean CLRS graphs, without training."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .graph_models import make_model
from .run_graph import dataset
from .training import write_json
from graph_tasks.model import ModelConfig


def clean_predictions(ckpt, data, device):
    model = make_model("bellman-ford", ModelConfig(**ckpt["config"])).to(device).eval()
    model.load_state_dict(ckpt["model"])
    batches = []
    with torch.inference_mode():
        for i in range(0, len(data), 16):
            batch = data.batch(list(range(i, min(i + 16, len(data)))), device)
            pointer, distance, reach = model(batch, ckpt["rounds"])
            batches.append(tuple(x.cpu().numpy() for x in (pointer.argmax(-1), distance, reach >= 0)))
    return tuple(np.concatenate(parts, axis=1) for parts in zip(*batches))


def stats(mask, pointer, distance, reach, hint_p, hint_d, hint_r, final_correct, previous):
    nodes = int(mask.sum())
    finite = mask & hint_r
    error = distance[finite].astype(np.float64) - hint_d[finite]
    result = dict(nodes=nodes, current_pointer_correct=int((mask & (pointer == hint_p)).sum()),
                  final_pointer_correct=int((mask & final_correct).sum()),
                  reach_correct=int((mask & (reach == hint_r)).sum()), finite_nodes=int(finite.sum()),
                  distance_mae=float(np.abs(error).mean()) if error.size else None,
                  distance_mean_signed_error=float(error.mean()) if error.size else None)
    if previous is not None:
        result.update(previous_final_wrong=int((mask & ~previous).sum()),
                      previous_final_correct=int((mask & previous).sum()),
                      wrong_to_right=int((mask & ~previous & final_correct).sum()),
                      right_to_wrong=int((mask & previous & ~final_correct).sum()))
    return result


def descendants(parent):
    # relation[g,u,v] means that u is a strict ancestor of v in the final reference tree.
    graphs, nodes = parent.shape
    target = np.arange(nodes)[None, :]
    row = np.arange(graphs)[:, None]
    ancestor = np.broadcast_to(target, parent.shape)
    relation = np.zeros((graphs, nodes, nodes), dtype=bool)
    for _ in range(nodes):
        above = parent[row, ancestor]
        if np.array_equal(above, ancestor):
            break
        relation[row, above, target] = True
        ancestor = above
    relation[:, np.arange(nodes), np.arange(nodes)] = False
    return relation


def compare(data, predictions, atol):
    fields = {k: v.numpy() for k, v in data.fields.items()}
    parent = fields["parent"]
    graphs, nodes = parent.shape
    graph_id = np.arange(graphs)
    last = fields["lengths"].astype(int) - 1
    rounds = len(predictions["C"][0])
    def hints(t):
        tick = np.minimum(t, last)
        return tuple(fields[k][graph_id, tick] for k in ("pi", "d", "reached"))
    final_p, final_d, final_r = hints(int(last.max()))
    if not np.array_equal(final_p, parent):
        raise ValueError("Last CLRS hint disagrees with final predecessor")
    child_of = descendants(parent)
    # NeighborhoodBlock reads self and the listed neighbors in each node's row.
    neighbors = (fields["weights"] != 0) | np.eye(nodes, dtype=bool)[None, :, :]
    nonsource = np.arange(nodes)[None, :] != fields["source"][:, None]
    history, per_graph = [], []
    prev_p, prev_d, prev_r = hints(0)
    discrete_ok = full_ok = None
    for r in range(1, rounds + 1):
        hint_p, hint_d, hint_r = hints(r)
        done = np.broadcast_to((r >= last)[:, None], parent.shape)
        updated = (hint_r != prev_r) | (hint_r & prev_r & (hint_d != prev_d))
        at_final = (hint_p == final_p) & (hint_r == final_r) & (~final_r | (hint_d == final_d))
        pending_downstream = (child_of & ~at_final[:, None, :]).any(2)
        groups = dict(all=np.ones_like(parent, dtype=bool), nonsource=nonsource,
                      updated_now=nonsource & updated, before_last_hint=nonsource & ~done,
                      at_or_after_last_hint=nonsource & done,
                      final_node_pending_descendant=nonsource & ~updated & at_final & pending_downstream)
        if r > 1:
            # One common denominator for both arms; check previous own and all neighbor readouts.
            groups["update_after_correct_discrete_neighborhood"] = nonsource & updated & discrete_ok
            groups["update_after_correct_neighborhood_with_distance"] = nonsource & updated & full_ok
        shared_discrete = np.ones_like(parent, dtype=bool)
        shared_full = shared_discrete.copy()
        for arm, (p, d, reach) in predictions.items():
            current_p, current_d, current_r = p[r-1], d[r-1], reach[r-1]
            final_correct = current_p == parent
            previous = p[r-2] == parent if r > 1 else None
            fields_ok = (current_p == hint_p) & (current_r == hint_r)
            shared_discrete &= fields_ok
            shared_full &= fields_ok & (~hint_r | (np.abs(current_d - hint_d) <= atol))
            for group, mask in groups.items():
                history.append(dict(round=r, arm=arm, group=group,
                                    **stats(mask, current_p, current_d, current_r, hint_p, hint_d,
                                            hint_r, final_correct, previous)))
            hits = final_correct.sum(1)
            per_graph.extend(dict(round=r, arm=arm, graph=int(i), last_hint=int(last[i]),
                                  final_pointer_correct=int(hits[i]), nodes=nodes,
                                  whole_graph_correct=bool(hits[i] == nodes)) for i in graph_id)
        discrete_ok = ~(neighbors & ~shared_discrete[:, None, :]).any(2)
        full_ok = ~(neighbors & ~shared_full[:, None, :]).any(2)
        prev_p, prev_d, prev_r = hint_p, hint_d, hint_r
    return dict(graphs=graphs, nodes_per_graph=nodes, rounds=history, by_graph=per_graph)


def analyze_pair(root, seed, device, atol):
    weights = {}
    swap_tables = {}
    for arm, regime in (("C", "normal"), ("D", "self_correction")):
        path = root / f"{arm.lower()}{seed}" / "ford" / "model.pt"
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if (ckpt["task"], ckpt.get("training", "normal"), ckpt["seed"]) != ("bellman-ford", regime, seed):
            raise ValueError(f"Wrong task, regime or seed in {path}")
        weights[arm] = ckpt
        swap_path = path.with_name("val-paired-swap.json")
        report = json.loads(swap_path.read_text(encoding="utf-8"))
        if (report["task"], report["training"], report["split"], report["rounds"]) != (
                "bellman-ford", regime, "val", ckpt["rounds"]):
            raise ValueError(f"Incompatible validation swap report: {swap_path}")
        swap = report["paired_swap"]
        held = swap["clean_target_correct"] - swap["target_correct_to_wrong"]
        if held + swap["target_wrong_to_correct"] != swap["swapped_target_correct"]:
            raise ValueError(f"Inconsistent target transitions: {swap_path}")
        swap_tables[arm] = dict(**swap, correct_to_correct=held, wrong_to_wrong=swap["applied"]
                                - swap["clean_target_correct"] - swap["target_wrong_to_correct"])
    if weights["C"]["rounds"] != weights["D"]["rounds"] or weights["C"]["config"] != weights["D"]["config"]:
        raise ValueError(f"C/D model configuration differs for seed {seed}")
    dose = weights["D"]["interventions"]
    applied = dose["applied"]
    for key in ("seed", "batch_size", "probability", "examples", "applied"):
        if swap_tables["C"][key] != swap_tables["D"][key]:
            raise ValueError(f"Different C/D validation swap protocol: {key}")
    result = dict(seed=seed, distance_atol=atol, train_dose=dose, val_paired_swap=swap_tables,
                  applied_at_or_after_last_hint_rate=dose["at_or_after_last_hint"]/applied if applied else None)
    for split in ("val", "test"):
        data = dataset("bellman-ford", split, None)
        result[split] = compare(data, {arm: clean_predictions(ckpt, data, device)
                                       for arm, ckpt in weights.items()}, atol)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--distance-atol", type=float, default=0.01,
                        help="Absolute CLRS distance tolerance for the extra conditional slice only")
    args = parser.parse_args()
    if not np.isfinite(args.distance_atol) or args.distance_atol < 0:
        parser.error("--distance-atol must be finite and nonnegative")
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in (17, 18, 19):
        target = args.output / f"ford-{seed}.json"
        write_json(target, analyze_pair(args.runs, seed, args.device, args.distance_atol))
        print(target, flush=True)
