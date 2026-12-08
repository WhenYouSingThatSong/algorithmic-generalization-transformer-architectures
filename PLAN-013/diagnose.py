"""PLAN-013 diagnosis: teacher-forced vs free running, and per-depth error origin.

Evaluation only; reads existing epoch-NNN.pt weights and never trains or writes weights.

Table labels keep the full run name (``D-write``); the model pathway uses the
single-letter group (``D``), mapped explicitly by ``GROUP_OF`` so an unknown name
raises instead of silently falling into the discrete branch.

Presets:
  ab  discrete arms on the same 32-node ID batch, teacher-forced and free running,
      counted on nodes whose definition depth is the current round, split by
      operand count (1/2/3). Name (VARIABLE head) and value (VALUE head) are
      recorded separately.
  cd  continuous arms on the same 128-node OOD batch, free running only, with a
      per-round per-depth breakdown, plus a final-round recount that must match
      the official evaluation numbers.

Round budget and batching follow ``train.evaluate``: each graph runs its own
``max depth + 1`` (capped at 36), grouped by identical budget inside each
``eval_batch`` slice.
"""
import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import train as training  # noqa: E402
from rollout import VALUE, build_model, teacher_target  # noqa: E402

RUNS = HERE.parent / "tmp/runs/plan013-small-s42"
GROUP_OF = {
    "A-clean": ("A", "clean"), "B-write": ("B", "write"), "B-read": ("B", "read"),
    "C-clean": ("C", "clean"), "D-write": ("D", "write"), "D-read": ("D", "read"),
}
PRESETS = {
    "ab": dict(labels=("A-clean", "B-write", "B-read"), epochs=(30, 100),
               manners=("teacher", "free"), split="id", graphs=1000),
    "cd": dict(labels=("C-clean", "D-write", "D-read"), epochs=(30, 100),
               manners=("free",), split="ood", graphs=1000),
}


def pathway(label):
    if label not in GROUP_OF:
        raise ValueError(f"unknown run label {label!r}; add it to GROUP_OF")
    return GROUP_OF[label]


def bump(store, key, values):
    store[key] = tuple(a + b for a, b in zip(store.get(key, (0,) * len(values)), values))


@torch.inference_mode()
def diagnose(model, tok, y, info, group, manner, graphs, eval_batch, max_rounds, device):
    """Counts per (round, depth, fan-in) plus per-round transitions and the final round."""
    model.eval()
    y, info = y[:graphs], info[:graphs]
    empty = tok.value_tok2idx["EMPTY"]
    continuous = group in ("C", "D")
    rows, transitions = Counter(), Counter()
    final = Counter()
    per_round = Counter()
    for start in range(0, len(y), eval_batch):
        x, yy, ii = training.read_batch((y, info), slice(start, start + eval_batch), tok)
        x, yy, ii = x.to(device), yy.to(device), ii.to(device)
        required = ii[..., 0].amax(1) + 1
        budgets = required.clamp(max=max_rounds)
        for budget in budgets.unique().tolist():
            picked = budgets == budget
            xx, y2, i2 = x[picked], yy[picked], ii[picked]
            depths = i2[..., 0]
            fan_in = (i2[..., 1::2] >= 0).sum(-1)
            h = model.token_embedder(xx) if continuous else xx
            previous = None
            for d in range(int(budget)):
                if continuous:
                    h, logits = model(h, True)
                else:
                    logits = model(h)
                pred = torch.stack([head.argmax(-1) for head in logits[:4]], -1)
                value_ok = pred[..., VALUE] == y2[..., VALUE]
                name_ok = pred[..., 1] == y2[..., 1]
                empty_now = pred[..., VALUE] == empty
                due = depths == d
                for f in (1, 2, 3):
                    pick = due & (fan_in == f)
                    bump(rows, (d, d, f), (int(pick.sum()), int((value_ok & pick).sum()),
                                           int((name_ok & pick).sum()), int((empty_now & pick).sum()),
                                           int(((~value_ok) & (~name_ok) & pick).sum())))
                seen = (depths >= 0) & (depths < d)
                keep_all = depths >= 0
                bump(per_round, d, (int(keep_all.sum()), int((value_ok & keep_all).sum())))
                if previous is not None:
                    bump(transitions, d, (int(seen.sum()),
                                          int((seen & previous & ~value_ok).sum()),      # lost
                                          int((seen & ~previous & value_ok).sum()),      # regained
                                          int((seen & ~previous & ~value_ok).sum()),     # still wrong
                                          int((seen & previous & value_ok).sum())))      # still right
                else:
                    bump(transitions, d, (int(seen.sum()), 0, 0, 0, 0))
                previous = value_ok
                if d == int(budget) - 1:
                    keep = depths >= 0
                    bump(final, (d,), (int(keep.sum()), int((value_ok & keep).sum()),
                                       int((empty_now & keep).sum()), len(y2)))
                if manner == "teacher":
                    h = teacher_target(xx, y2, depths, d)
                elif not continuous:
                    h = torch.stack([head.argmax(-1) for head in logits], -1)
                    h[..., 4:] = 0
    return rows, transitions, final, per_round


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=sorted(PRESETS), required=True)
    parser.add_argument("--runs", type=Path, default=RUNS, help="Queue output root containing the arm directories.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, nargs="+", help="Saved epoch weights to diagnose (default: 30 100).")
    parser.add_argument("--split", choices=("train", "id", "ood"), help="Default: ID for ab, OOD for cd.")
    parser.add_argument("--data", type=Path, help="Dataset file for this split; defaults to its recorded run.json path.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--final-out", type=Path, default=None,
                        help="Write the final-round recount here for comparison with train.evaluate.")
    parser.add_argument("--graphs", type=int, default=None)
    parser.add_argument("--eval-batch", type=int, default=32,
                        help="Must match the official evaluation batching for the final recount.")
    parser.add_argument("--max-rounds", type=int, default=36)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    spec = PRESETS[args.preset]
    split = args.split or spec["split"]
    epochs = args.epochs or spec["epochs"]
    if len(set(epochs)) != len(epochs) or min(epochs) < 1:
        parser.error("epochs must be positive and distinct")
    if min(args.eval_batch, args.max_rounds) < 1 or (args.graphs is not None and args.graphs < 1):
        parser.error("graphs, eval-batch and max-rounds must be positive")
    if args.final_out and args.final_out.resolve() == args.out.resolve():
        parser.error("--out and --final-out must be different files")
    directories = {label: args.runs / f"{label}-2L16H128-s{args.seed}" for label in spec["labels"]}
    data_path = args.data
    if data_path is None:
        manifest = directories[spec["labels"][0]] / "run.json"
        data_path = Path(json.loads(manifest.read_text(encoding="utf-8"))["paths"][split])
    if not data_path.is_file():
        parser.error(f"missing {split} data: {data_path}; use --data if the file moved")
    data_hash = training.digest(data_path)
    y, info = training.load_split(data_path, split)
    graphs = args.graphs if args.graphs is not None else min(spec["graphs"], len(y))
    if graphs > len(y):
        parser.error(f"requested {graphs} graphs but {data_path} has {len(y)}")
    torch.set_num_threads(int(os.environ.get("PLAN013_THREADS", "8")))
    torch.set_float32_matmul_precision("medium")
    device = torch.device(args.device)
    model, tok = build_model()
    model.to(device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.final_out:
        args.final_out.parent.mkdir(parents=True, exist_ok=True)
    out_rows, final_rows = [], []
    for label in spec["labels"]:
        group, site = pathway(label)
        for epoch in epochs:
            path = directories[label] / f"epoch-{epoch:03d}.pt"
            payload = torch.load(path, map_location="cpu", weights_only=False)
            ident = payload["identity"]
            if (ident["seed"], ident["group"], ident["site"], payload["epoch"]) != (args.seed, group, site, epoch):
                raise ValueError(f"{path}: checkpoint does not match the requested seed, arm and epoch")
            matches = data_hash == ident["data_sha256"][split]
            if not matches and args.data is None:
                raise ValueError(f"{path}: {split} dataset differs from the recorded split")
            model.load_state_dict(payload["model"])
            for manner in spec["manners"]:
                meta = dict(label=label, group=group, site=site, seed=args.seed, epoch=epoch, manner=manner,
                            split=split, graphs=graphs, data_sha256=data_hash, matches_run_split=matches)
                rows, transitions, final, per_round = diagnose(model, tok, y, info, group, manner, graphs,
                                                             args.eval_batch, args.max_rounds, device)
                for (round_, depth, fan), (nodes, value_ok, name_ok, empty_now, both) in sorted(rows.items()):
                    out_rows.append(dict(preset=args.preset, **meta, round=round_, depth=depth, fan_in=fan,
                                         status="due", nodes=nodes, value_correct=value_ok,
                                         name_correct=name_ok, empty=empty_now, both_wrong=both,
                                         lost="", regained="", still_wrong="", still_right=""))
                for round_, (seen, lost, regained, still_wrong, still_right) in sorted(transitions.items()):
                    out_rows.append(dict(preset=args.preset, **meta, round=round_, depth=-1, fan_in=-1,
                                         status="transition", nodes=seen, value_correct="",
                                         name_correct="", empty="", both_wrong="", lost=lost,
                                         regained=regained, still_wrong=still_wrong, still_right=still_right))
                for round_, (seen_all, ok_all) in sorted(per_round.items()):
                    out_rows.append(dict(preset=args.preset, **meta, round=round_, depth=-2, fan_in=-1,
                                         status="round_all", nodes=seen_all, value_correct=ok_all,
                                         name_correct="", empty="", both_wrong="", lost="",
                                         regained="", still_wrong="", still_right=""))
                for (round_,), (nodes, value_ok, empty_now, num_graphs) in sorted(final.items()):
                    final_rows.append(dict(**meta, graphs_in_bucket=num_graphs, round=round_,
                                           nodes=nodes, value_correct=value_ok,
                                           empty=empty_now))
                print(f"{label} s{args.seed} e{epoch} {manner} {split}: "
                      f"{sum(v[1] for v in final.values())}/{sum(v[0] for v in final.values())} final nodes", flush=True)
    fields = ["preset", "label", "group", "site", "seed", "epoch", "manner", "split", "graphs",
              "data_sha256", "matches_run_split", "round",
              "depth", "fan_in", "status", "nodes", "value_correct", "name_correct", "empty",
              "both_wrong", "lost", "regained", "still_wrong", "still_right"]
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"wrote {args.out} rows={len(out_rows)}")
    if args.final_out:
        with args.final_out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(final_rows[0]))
            writer.writeheader()
            writer.writerows(final_rows)
        print(f"wrote {args.final_out} rows={len(final_rows)}")


if __name__ == "__main__":
    main()
