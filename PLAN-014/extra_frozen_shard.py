"""Run one shard of the extra frozen collection on its own GPU.

The per-case routine is idempotent (it verifies an existing case and raises on a
changed one), so shards can be launched on disjoint case lists. After all shards
finish, run the original ``stage1_extra_frozen.py`` once to write the manifest.
"""
import argparse
from pathlib import Path
import sys
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stage1_extra_frozen as E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if not 0 <= a.shard < a.shards:
        ap.error("shard must be in [0, shards)")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    reference = E.read_json(E.REFERENCE)["splits"]
    data = E.load_data(E.WIDE_CACHE, reference)
    E.DEST.mkdir(parents=True, exist_ok=True)
    graphs = E.DEST / "graphs"
    graphs.mkdir(exist_ok=True)
    if not all((graphs / f"{split}.csv").is_file() for split in E.SPLITS):
        for split in E.SPLITS:
            scratch = (graphs / f"{split}.csv").with_suffix(".tmp")
            E.write_graphs(scratch, data[split])
            scratch.replace(graphs / f"{split}.csv")
    cases = [(kind, cell, seed) for seed in E.SEEDS
             for kind, cells in (("clean", E.CLEAN), ("tf", E.TF)) for cell in cells]
    mine = cases[a.shard::a.shards]
    print(f"shard {a.shard}/{a.shards}: {len(mine)} cases", flush=True)
    for kind, cell, seed in mine:
        E.collect(E.DEST, kind, cell, seed, data, reference, a.device)
    print(f"shard {a.shard} done", flush=True)


if __name__ == "__main__":
    main()
