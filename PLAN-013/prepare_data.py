"""Prepare the independent N32 development split with the original DAG generator."""
import argparse
import os
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments/configs/B-M6-Nodes32-ADD-L4H16D384-DeBERTa/data_config.yaml"


def make_split(split, count, seed):
    # The historical generator uses sibling imports, including its own tokenizers.py.
    sys.path.insert(0, str(ROOT / "experiments"))
    sys.path.insert(0, str(ROOT))
    from generate_data import generate_dataset
    from tokenizers import build_factored_tokenizer
    from Simtransformer.simtransformer.utils import EasyDict

    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    spec = dict(config["val_dag_config" if split == "ood" else "dag_config"])
    spec["num_samples"] = count
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    y, info = generate_dataset(EasyDict(spec), build_factored_tokenizer(config))
    if not torch.all((info[..., 0] >= 0).sum(1) == spec["num_nodes"]):
        raise ValueError("generator produced an incomplete graph")
    return {"tokenized_dataset": y, "dataset_info": info,
            "plan013": {"split": split, "seed": seed, "dag_config": spec}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("id", "train", "ood"), default="id")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # train/ood are fallbacks when historical artifacts are unavailable, never
    # presented as the original data: persist their provenance in each artifact.
    count, seed = {"id": (1000, 13001), "train": (50000, 13002),
                   "ood": (1000, 13003)}[args.split]
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = make_split(args.split, count, seed)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as f:
        temporary = Path(f.name)
    try:
        torch.save(data, temporary)
        # Publish only the complete file; a concurrent preparer cannot clobber it.
        os.link(temporary, args.output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
