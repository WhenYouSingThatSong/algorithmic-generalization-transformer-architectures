"""Exercise one optimizer update per wide-cache candidate, with a single validation batch."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import torch

import stage1_train as training
from stage1_codebook_eval import evaluate_checkpoint
from stage1_data import CachedGraphs, WIDE_CACHE, collate, prepare_split
from stage1_eval import evaluate as evaluate_rollout, write_reports
from stage1_model import LoopModel, ModelConfig
from stage1_smoke import write


PLAN = Path(__file__).resolve().parent
CASES = (("A", "classification"), ("C0", "classification"), ("C", "classification"),
         ("A", "regression"), ("C", "regression"))


def run(cache, out, device, batch_size, classes):
    # fit() sees entire tiny splits. Check them against the beginning of the actual wide cache.
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        tiny = work / "cache"
        sources = {}
        for split in ("train", "val_id"):
            actual = CachedGraphs(cache, split, wide=True)
            prepare_split(tiny, split, batch_size, wide=True)
            subset = CachedGraphs(tiny, split, wide=True)
            for i, ex in enumerate(subset):
                original = actual[i]
                for k in vars(ex):
                    if not np.array_equal(getattr(ex, k), getattr(original, k)):
                        raise ValueError(f"smoke input differs at {split}/{i}/{k}")
            sources[split] = dict(full_payload_sha256=actual.meta["payload_sha256"],
                                  batch_payload_sha256=subset.meta["payload_sha256"],
                                  seeds=[g.seed for g in subset], bases=[g.base for g in subset])
        batch = collate(CachedGraphs(tiny, "val_id", wide=True)[:])
        rows = []
        for arm, head in CASES:
            cfg = ModelConfig(arm=arm, distance_head_type=head, dist_enc="scalar_fourier",
                              num_distance_classes=classes, layers_per_round=2, feedback_grad="detach",
                              readout_scale=1. if head == "classification" else 100.)
            name = f"{arm}-{head}"
            checkpoint_dir = work / name
            opened = []
            def recorded_loader(path, split):
                if split not in ("train", "val_id"):
                    raise AssertionError(f"training opened {split}")
                opened.append(split)
                return CachedGraphs(path, split, wide=True)
            with patch.object(training, "CachedGraphs", recorded_loader):
                training.fit(tiny, checkpoint_dir, cfg, 42, 1, batch_size, .001, device,
                             teacher_forcing_steps=1)
            checkpoint = checkpoint_dir / "best_id.pt"
            log = json.loads((checkpoint_dir / "training.jsonl").read_text(encoding="utf-8").strip())
            warm = torch.load(checkpoint_dir / "warmup.pt", map_location="cpu", weights_only=True)
            if (warm["global_step"] != 1 or log["measured_steps"] != 1 or
                    opened != ["train", "val_id"] or not log["best_updated"]):
                raise RuntimeError("one-update training or validation isolation failed")
            del warm
            dest = out / name
            evaluate_checkpoint(checkpoint, tiny, dest, device=device,
                                batch_size=batch_size, max_batches=1)
            model = LoopModel(cfg)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
            rollout = evaluate_rollout(model, [batch], device)
            write_reports({"val_id": rollout}, dest / "rollout")
            if set(rollout) != {"basic", "rollout", "oracle", "natural_errors", "trust_probe"}:
                raise RuntimeError("missing rollout diagnostic")
            rows.append(dict(name=name, config=asdict(cfg), training=log, splits_opened=opened,
                             warmup_step=1, evaluation_path=name, rollout_blocks=list(rollout)))
        write(out / "smoke.json", dict(passed=True, smoke_only=True, graphs_per_batch=batch_size,
                                       optimizer_updates_per_case=1, device=device,
                                       inputs=sources, cases=rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=WIDE_CACHE)
    p.add_argument("--out", type=Path, default=PLAN / "stage1-smoke/wide-codebook/smoke")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-distance-classes", type=int, default=144)
    args = p.parse_args()
    if args.batch_size <= 0:
        p.error("batch size must be positive")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    run(args.cache, args.out, args.device, args.batch_size, args.num_distance_classes)


if __name__ == "__main__":
    main()
