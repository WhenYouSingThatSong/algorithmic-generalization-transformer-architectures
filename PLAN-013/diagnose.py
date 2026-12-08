"""PLAN-013 diagnosis: teacher-forced vs free running, and per-depth error origin.

Evaluation only. Reads existing epoch-NNN.pt weights; never trains or writes weights.

Two presets:
  ab  discrete arms, the same 32-node ID batch, teacher-forced and free running,
      counted on the nodes whose definition depth is the current round and split
      by operand count (1/2/3).
  cd  continuous arms on the same 128-node OOD batch, free running only, with a
      per-round per-depth breakdown of new nodes, lost earlier-correct values and
      still-empty slots.

Name and value are recorded separately: VARIABLE (the pointer/name head) and
VALUE (the number head).
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import train as training  # noqa: E402
from rollout import VALUE, blank_input, build_model, teacher_target  # noqa: E402

RUNS = HERE.parent / "tmp/runs/plan013-small-s42"
PRESETS = {
    "ab": dict(groups=("A-clean", "B-write", "B-read"), epochs=(30, 100),
               manners=("teacher", "free"), split="id", graphs=1000),
    "cd": dict(groups=("C-clean", "D-write"), epochs=(30, 100),
               manners=("free",), split="ood", graphs=1000),
}


def bump(store, key, values):
    store[key] = tuple(a + b for a, b in zip(store.get(key, (0,) * len(values)), values))


@torch.no_grad()
def diagnose(model, tok, y, info, group, manner, graphs, chunk, device):
    """Return per-(round, depth, fan-in) counts for one checkpoint on one batch."""
    model.eval()
    y, info = y[:graphs], info[:graphs]
    depths, fan_in = info[..., 0], (info[..., 1::2] >= 0).sum(-1)
    empty = tok.value_tok2idx["EMPTY"]
    continuous = group in ("C", "D")
    rows = {}
    losts = {}

    for start in range(0, len(y), chunk):
        stop = min(start + chunk, len(y))
        # Same slicing and blanking as evaluate(): read_batch trims trailing padding.
        x, yy, ii = training.read_batch((y, info), torch.arange(start, stop), tok)
        x, yy, ii = x.to(device), yy.to(device), ii.to(device)
        dd, ff = ii[..., 0], (ii[..., 1::2] >= 0).sum(-1)
        rounds = int(dd.max()) + 1
        h = model.token_embedder(x) if continuous else x
        first_ok = torch.zeros_like(dd, dtype=torch.bool)
        for d in range(rounds):
            if continuous:
                h, logits = model(h, True)
            else:
                logits = model(h)
            pred = torch.stack([head.argmax(-1) for head in logits[:4]], -1)
            value_ok = pred[..., VALUE] == yy[..., VALUE]
            name_ok = pred[..., 1] == yy[..., 1]
            empty_now = pred[..., VALUE] == empty
            due = dd == d
            for f in (1, 2, 3):
                pick = due & (ff == f)
                n = int(pick.sum())
                bump(rows, (d, d, f), (n, int((value_ok & pick).sum()),
                                       int((name_ok & pick).sum()), int((empty_now & pick).sum()),
                                       int(((~value_ok) & (~name_ok) & pick).sum())))
            earlier = (dd >= 0) & (dd < d)
            lost = earlier & first_ok & ~value_ok
            bump(losts, d, (int(earlier.sum()), int(lost.sum()), int((empty_now & earlier).sum())))
            first_ok = first_ok | (due & value_ok)
            if manner == "teacher":
                h = teacher_target(x, yy, dd, d)
            elif not continuous:
                # Same feedback as rollout: every head, with the two auxiliary factors zeroed.
                h = torch.stack([head.argmax(-1) for head in logits], -1)
                h[..., 4:] = 0
    return rows, losts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=sorted(PRESETS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--graphs", type=int, default=None)
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--data", type=Path, default=None,
                        help="Override the split file; defaults to the run outputs.")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    spec = dict(PRESETS[args.preset])
    graphs = args.graphs or spec["graphs"]
    data_path = args.data or (RUNS.parent / "plan013-small-s42" /
                              ("id-n32-seed13001.pt" if spec["split"] == "id"
                               else "val_data.pt"))
    if not data_path.is_file():
        data_path = HERE.parent / "experiments/data/Tr32Test128-ADD/val_data.pt"
    y, info = training.load_split(data_path, spec["split"])
    torch.set_num_threads(8)
    device = torch.device(args.device)
    model, tok = build_model()
    model.to(device)
    torch.set_float32_matmul_precision("medium")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for group in spec["groups"]:
        for epoch in spec["epochs"]:
            path = RUNS / f"{group}-2L16H128-s42" / f"epoch-{epoch:03d}.pt"
            payload = torch.load(path, map_location="cpu", weights_only=False)
            model.load_state_dict(payload["model"])
            for manner in spec["manners"]:
                counts, losts = diagnose(model, tok, y, info, group, manner, graphs, args.chunk, device)
                for (round_, depth, fan), (nodes, value_ok, name_ok, empty_now, both_wrong) in sorted(counts.items()):
                    rows.append(dict(preset=args.preset, group=group, epoch=epoch, manner=manner,
                                     split=spec["split"], graphs=graphs, round=round_, depth=depth,
                                     fan_in=fan, nodes=nodes, value_correct=value_ok,
                                     name_correct=name_ok, empty=empty_now, both_wrong=both_wrong,
                                     lost="", 
                                     status=("earlier" if depth < 0 else "due")))
                for round_, (earlier, lost, empty_earlier) in sorted(losts.items()):
                    rows.append(dict(preset=args.preset, group=group, epoch=epoch, manner=manner,
                                     split=spec["split"], graphs=graphs, round=round_, depth=-1,
                                     fan_in=-1, nodes=earlier, value_correct="", name_correct="",
                                     empty=empty_earlier, both_wrong="", lost=lost, status="earlier"))
                print(f"{group} e{epoch} {manner}: rounds {max(r for r,_,_ in counts)+1}", flush=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["preset", "group", "epoch", "manner", "split", "graphs",
                                               "round", "depth", "fan_in", "status", "nodes",
                                               "value_correct", "name_correct", "empty", "both_wrong", "lost"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.out} rows={len(rows)}")


if __name__ == "__main__":
    main()
