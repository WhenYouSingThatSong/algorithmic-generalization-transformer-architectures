"""Train one 2L16H128 mod-23 A/B/C/D arm; checkpoints are epoch boundaries."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import torch
import yaml

from rollout import CONFIG, MODEL_CONFIG, blank_input, build_model, rollout, schedule


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=list("ABCD"), required=True)
    parser.add_argument("--site", choices=("clean", "write", "read"), required=True,
                        help="clean for A/C, write or read for B/D")
    parser.add_argument("--seed", type=int, default=42)
    for split in ("train", "id", "ood"):
        parser.add_argument(f"--{split}-data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--eval-batch", type=int, default=4)
    parser.add_argument("--stage", type=int, default=50,
                        help="Epochs per selection stage; each stage keeps its top-k OOD weights.")
    parser.add_argument("--top-k", type=int, default=3,
                        help="Per-stage checkpoints selected by the N128 (OOD) validation loss.")
    parser.add_argument("--resume", action="store_true", help="Continue from last.pt at its next epoch.")
    args = parser.parse_args()
    if min(args.epochs, args.microbatch, args.eval_batch) < 1:
        parser.error("epochs and batch sizes must be positive")
    if min(args.stage, args.top_k) < 1:
        parser.error("stage length and top-k must be positive")
    if (args.group in ("A", "C")) != (args.site == "clean"):
        parser.error("A/C require --site clean; B/D require --site write or --site read")
    return args


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split(path, split):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    y, info = blob["tokenized_dataset"], blob["dataset_info"]
    if (y.ndim != 3 or y.shape[2] != 6 or info.shape != y.shape or
            not len(y) or not y.dtype in (torch.int32, torch.int64) or
            not info.dtype in (torch.int32, torch.int64)):
        raise ValueError(f"{path}: expected nonempty, integer six-factor labels and DAG metadata")
    nodes = 128 if split == "ood" else 32
    for block in info[..., 0].split(256):
        if not ((block >= 0).sum(1) == nodes).all():
            raise ValueError(f"{path}: expected exactly {nodes} result slots per graph")
        if split != "ood" and block.max() > 6:
            raise ValueError(f"{path}: ID and training graphs must have depth <= 6")
    return y, info


def read_batch(data, indices, tok):
    labels, metadata = (tensor[indices].long() for tensor in data)
    # All real tokens precede padding; preserve the original position indices.
    valid = labels[..., 0] != tok.syntax_tok2idx[tok.PAD]
    length = int(torch.nonzero(valid.any(0))[-1, 0]) + 1
    y, info = labels[:, :length], metadata[:, :length]
    return blank_input(y, tok), y, info


def train_epoch(model, optimizer, data, tok, args, epoch, budget, device):
    model.train()
    order = torch.randperm(len(data[0]), generator=torch.Generator().manual_seed(args.seed + epoch))
    gate_rng = torch.Generator().manual_seed(args.seed + 1_000_003 + epoch)
    slot_rng = torch.Generator().manual_seed(args.seed + 2_000_003 + epoch)
    counts = Counter({key: 0 for key in ("gate_on_batches", "candidate_slots", "candidates_in_open_batches",
                     "requested_slots", "applied_slots", "no_invertible_leaf", "affected_examples",
                     "clean_batches", "before_matches_truth", "after_matches_intended_wrong",
                     "after_differs_from_truth", "readout_changed", "changed_to_intended_wrong",
                     "correct_to_wrong", "examples_with_changed_readout")})
    slice_losses = {"clean": torch.zeros((), device=device), "applied": torch.zeros((), device=device)}
    slice_examples = Counter()
    for indices in order.split(budget["batch_size"]):
        x, y, info = read_batch(data, indices, tok)
        rounds = min(int(info[..., 0].max()) + 1, budget["max_train_loop"])
        plan, dose = schedule(y, info, rounds, args.site, gate_rng, slot_rng)
        counts.update(dose)
        bucket = "applied" if dose["applied_slots"] else "clean"
        slice_examples[bucket] += len(x)
        optimizer.zero_grad(set_to_none=True)
        for start in range(0, len(x), args.microbatch):
            stop = min(start + args.microbatch, len(x))
            inputs = (tensor[start:stop].to(device) for tensor in (x, y, info))
            events = {d: e.part(start, stop) for d, e in plan.items()}
            loss, _, audit = rollout(model, *inputs, args.group, rounds, events,
                                     training=True, donor_chunk=args.microbatch)
            (loss * ((stop - start) / len(x))).backward()
            slice_losses[bucket] += loss.detach() * (stop - start)
            counts.update(audit)
        # The infinite clipping threshold leaves every finite gradient unchanged.
        torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
        optimizer.step()
    n = counts["examples"]
    conditioning = {k: {"examples": slice_examples[k], "loss_sum": float(v),
                        "mean_loss": float(v / slice_examples[k]) if slice_examples[k] else None}
                    for k, v in slice_losses.items()}
    return {"site": args.site, "loss": float(sum(slice_losses.values()) / n), "dose": dict(counts),
            "loss_by_batch_type": conditioning,
            "affected_per_100": 100 * counts["affected_examples"] / n,
            "slots_per_100": 100 * counts["applied_slots"] / n,
            "clean_batch_fraction": counts["clean_batches"] / counts["batches"]}


@torch.inference_mode()
def evaluate(model, data, tok, args, max_rounds, device):
    model.eval()
    totals = Counter()
    rounds_hist = Counter()
    by_round = {}
    loss_sum = 0.
    for start in range(0, len(data[0]), args.eval_batch):
        x, y, info = read_batch(data, slice(start, start + args.eval_batch), tok)
        x, y, info = (tensor.to(device) for tensor in (x, y, info))
        # Use each graph's own depth+1 (and the historical cap), independent of batch companions.
        required = info[..., 0].amax(1) + 1
        for time_budget in required.clamp(max=max_rounds).unique().tolist():
            picked = required.clamp(max=max_rounds) == time_budget
            xx, yy, ii = x[picked], y[picked], info[picked]
            curve = []
            loss, pred, _ = rollout(model, xx, yy, ii, args.group, time_budget, {},
                                    training=False, curve=curve)
            for r, (nodes_seen, values, graphs_solved) in enumerate(torch.stack(curve).cpu().tolist(), 1):
                entry = by_round.setdefault(r, Counter())
                entry.update(graphs=len(yy), nodes=nodes_seen, value_correct=values,
                             graph_values_correct=graphs_solved)
            loss_sum += float(loss) * len(yy)
            valid = yy[..., 0] != tok.syntax_tok2idx[tok.PAD]
            nodes = ii[..., 0] >= 0
            value_ok = pred[..., 3] == yy[..., 3]
            token_ok = (pred == yy[..., :4]).all(-1)
            totals.update(graphs=len(yy), nodes=int(nodes.sum()),
                          value_correct=int((value_ok & nodes).sum()),
                          graph_values_correct=int((value_ok | ~nodes).all(1).sum()),
                          full_sequence_correct=int((token_ok | ~valid).all(1).sum()),
                          cap_limited_graphs=int((required[picked] > time_budget).sum()))
            rounds_hist[time_budget] += len(yy)
    for record in by_round.values():
        record["node_value_accuracy"] = record["value_correct"] / record["nodes"]
        record["graph_value_accuracy"] = record["graph_values_correct"] / record["graphs"]
    return {**totals, "rounds_histogram": dict(rounds_hist), "loss": loss_sum / totals["graphs"],
            "progress_to_final_values": by_round,
            "node_value_accuracy": totals["value_correct"] / totals["nodes"],
            "graph_value_accuracy": totals["graph_values_correct"] / totals["graphs"],
            "first4_full_sequence_accuracy": totals["full_sequence_correct"] / totals["graphs"]}


def atomic_save(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def materialise_stages(history, out, identity, args):
    """Copy each stage's top-k weights (ranked by the N128/OOD validation loss) and its last weights."""
    stages = {}
    for row in history:
        stages.setdefault((row["epoch"] - 1) // args.stage + 1, []).append(row)
    for index, rows in sorted(stages.items()):
        for rank, row in enumerate(sorted(rows, key=lambda r: (r["ood"]["loss"], r["epoch"]))[:args.top_k], 1):
            source = out / f"epoch-{row['epoch']:03d}.pt"
            if not source.is_file():
                continue
            payload = torch.load(source, map_location="cpu", weights_only=False)
            atomic_save(out / f"stage-{index:02d}-top{rank}.pt",
                        dict(epoch=row["epoch"], ood_loss=row["ood"]["loss"], id_loss=row["id"]["loss"],
                             identity=identity, model=payload["model"]))
        final = max(rows, key=lambda r: r["epoch"])
        source = out / f"epoch-{final['epoch']:03d}.pt"
        if source.is_file():
            payload = torch.load(source, map_location="cpu", weights_only=False)
            atomic_save(out / f"stage-{index:02d}-last.pt",
                        dict(epoch=final["epoch"], ood_loss=final["ood"]["loss"],
                             id_loss=final["id"]["loss"], identity=identity, model=payload["model"]))


def main():
    args = arguments()
    # Tiny tensors: many threads only add synchronisation overhead and oversubscribe the host.
    torch.set_num_threads(int(os.environ.get("PLAN013_THREADS", "8")))
    device = torch.device(args.device)
    budget = yaml.safe_load((CONFIG / "train_config.yaml").read_text())
    torch.set_float32_matmul_precision(budget["matmul_precision"])
    torch.manual_seed(args.seed)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    last = out / "last.pt"
    interrupted_start = args.resume and not last.is_file()
    if interrupted_start:
        initial = out / "run.json"
        known = {"run.json", "metrics.json", "last.pt.tmp", "metrics.json.tmp", "run.json.tmp"}
        if (not initial.is_file() or any(path.name not in known for path in out.iterdir())
                or ((out / "metrics.json").exists() and
                    json.loads((out / "metrics.json").read_text(encoding="utf-8")) != [])):
            raise ValueError(f"{out}: no complete checkpoint or verifiable epoch-zero manifest")
    if not args.resume and any(out.iterdir()):
        raise FileExistsError(f"use an empty output directory or --resume: {out}")
    paths = {"train": args.train_data, "id": args.id_data, "ood": args.ood_data}
    hashes = {k: digest(v) for k, v in paths.items()}
    if len(set(hashes.values())) != 3:
        raise ValueError("training, ID and OOD must be separate dataset files")
    splits = {k: load_split(v, k) for k, v in paths.items()}
    model, tok = build_model()
    model.to(device)
    adam = budget["AdamW_optimizer_config"]
    optimizer = torch.optim.AdamW(model.parameters(), **adam)
    identity = dict(protocol="mod23-prewrite-preread-2L16H128-v2", group=args.group, site=args.site,
                    width=model.model_config.hidden_size, heads=model.model_config.num_heads,
                    layers=model.model_config.num_layers, batch_probability=.05, slot_probability=.5,
                    donor_age="max(completed_rounds,producer_depth+1)",
                    seed=args.seed, microbatch=args.microbatch, eval_batch=args.eval_batch,
                    device_type=device.type, data_sha256=hashes, torch=str(torch.__version__),
                    train_batch=budget["batch_size"], train_cap=budget["max_train_loop"],
                    eval_cap=budget["max_val_loop"], optimizer=adam,
                    model_config=dict(model.model_config),
                    source_sha256={p.name: digest(p) for p in
                                   (Path(__file__), Path(__file__).with_name("rollout.py"), MODEL_CONFIG,
                                    Path(__file__).with_name("events.py"),
                                    CONFIG.parents[1] / "model.py",
                                    CONFIG.parents[2] / "Simtransformer/simtransformer/model_base.py")})
    history = []
    if interrupted_start:
        initial_identity = json.loads((out / "run.json").read_text(encoding="utf-8"))["identity"]
        if initial_identity != json.loads(json.dumps(identity)):
            raise ValueError("interrupted first epoch belongs to a different training configuration")
    if args.resume and not interrupted_start:
        saved = torch.load(last, map_location="cpu", weights_only=False)
        if saved["identity"] != identity:
            raise ValueError("checkpoint differs from requested data, model, code or training settings")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        history = saved["history"]
        del saved
        completed = len(history)
        previous_weights = out / f"epoch-{completed:03d}.pt"
        if not previous_weights.exists():
            atomic_save(previous_weights, dict(epoch=completed, identity=identity,
                                               model=model.state_dict()))
        if completed % args.stage == 0:
            materialise_stages(history, out, identity, args)
        if completed >= args.epochs:
            materialise_stages(history, out, identity, args)
            write_json(out / "metrics.json", history)
            print(f"Already complete through epoch {completed}.", flush=True)
            return
    write_json(out / "run.json", dict(identity=identity, paths={k: str(v.resolve()) for k,v in paths.items()},
                                      examples={k: len(v[0]) for k,v in splits.items()},
                                      requested_epochs=args.epochs))
    # Recover a missing sidecar if the previous process stopped after checkpoint rename.
    write_json(out / "metrics.json", history)
    for epoch in range(len(history) + 1, args.epochs + 1):
        started = time.perf_counter()
        train_started = time.perf_counter()
        row = {"epoch": epoch, "train": train_epoch(model, optimizer, splits["train"], tok, args,
                                                    epoch, budget, device)}
        row["train_seconds"] = time.perf_counter() - train_started
        for name in ("id", "ood"):
            eval_started = time.perf_counter()
            row[name] = evaluate(model, splits[name], tok, args, budget["max_val_loop"], device)
            row[f"{name}_seconds"] = time.perf_counter() - eval_started
        row["seconds"] = time.perf_counter() - started
        history.append(row)
        state = dict(identity=identity, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     cpu_rng=torch.get_rng_state(), history=history,
                     cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
        atomic_save(last, state)
        # Per-epoch weights feed the stage selection; they are small (about 2.4 MB each).
        atomic_save(out / f"epoch-{epoch:03d}.pt",
                    dict(epoch=epoch, identity=identity, model=model.state_dict()))
        if epoch % args.stage == 0 or epoch == args.epochs:
            materialise_stages(history, out, identity, args)
        write_json(out / "metrics.json", history)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
