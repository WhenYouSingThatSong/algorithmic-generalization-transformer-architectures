"""Prepare and batch fixed bands-b graphs for the clean PLAN-014 baselines."""

import argparse
import hashlib
import json
import os
import random
import tempfile
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from graph_data import CANDIDATES, sample_graph


DEFAULT_CACHE = Path(__file__).resolve().parents[1] / "tmp" / "plan014-stage1-cache"
WIDE_CACHE = DEFAULT_CACHE.with_name("plan014-stage1-wide-cache")
SEED_START = {"train": 1_000_000, "val_id": 2_000_000, "test_id": 3_000_000,
              "depth12": 4_000_000, "depth16": 5_000_000, "depth20": 6_000_000,
              "width": 7_000_000, "shift": 3_000_000, "sparse": 8_000_000}
TEST_SPLITS = tuple(name for name in SEED_START if name not in ("train", "val_id"))
NEIGHBOR_SLOTS = 5
FORMAT = "plan014-stage1-bands-b-v1"
WIDE_FORMAT = "plan014-stage1-bands-b-wide-b-v1"
WIDE_BASE_RULE = "independent-uniform-0-115-depth0-shift100-v1"
ARRAYS = ("index", "neighbors", "weights", "distance", "parent_bits")


def generator_digest():
    digest = hashlib.sha256()
    for name in ("graph_data.py", "simulator.py"):
        digest.update(Path(__file__).with_name(name).read_text(encoding="utf-8").encode())
    return digest.hexdigest()


def payload_digest(arrays):
    digest = hashlib.sha256()
    for name in ARRAYS:
        arr = arrays[name]
        digest.update(str((name, arr.dtype.str, arr.shape)).encode())
        digest.update(memoryview(arr).cast("B"))
    return digest.hexdigest()


@dataclass(frozen=True)
class Example:
    seed: int
    source: int
    base: int
    depth: int
    revision_rate: float
    tie_fraction: float
    neighbors: np.ndarray
    weights: np.ndarray
    distance: np.ndarray
    parent_bits: np.ndarray


def make_example(split, seed):
    family = "id" if split in ("train", "val_id", "test_id") else split
    sample = sample_graph(family, seed, CANDIDATES["bands-b"])
    graph, trace = sample.graph, sample.trace
    neighbors = np.full((graph.n, NEIGHBOR_SLOTS), -1, dtype=np.int16)
    weights = np.zeros_like(neighbors, dtype=np.uint8)
    slots = []
    for v, incoming in enumerate(graph.incoming):
        if len(incoming) > NEIGHBOR_SLOTS:
            raise ValueError(f"{split} seed {seed}: degree exceeds the bands-b bound")
        lookup = {}
        for k, (u, w) in enumerate(incoming):
            neighbors[v, k], weights[v, k] = u, w
            lookup[u] = 1 << k
        slots.append(lookup)
    distances = [[-1 if d is None else d for d in state] for state in trace.distances]
    parent_bits = [[sum(slots[v][u] for u in parents) for v, parents in enumerate(step)]
                   for step in trace.parents]
    return Example(seed, graph.source, graph.base, trace.H, sample.descriptors["revision_rate"],
                   sample.descriptors["tie_fraction"], neighbors, weights,
                   np.asarray(distances, dtype=np.int16), np.asarray(parent_bits, dtype=np.uint8))


def wide_base(split, seed):
    """Draw from a separate PRNG stream; the topology never enters its seed or bounds."""
    if split not in SEED_START:
        raise ValueError(f"unknown split {split!r}")
    if split.startswith("depth"):
        return 0
    if split == "shift":
        return 100
    return random.Random(f"plan014-wide-base-v1/{split}/{seed}").randrange(116)


def with_wide_base(example, split):
    base = wide_base(split, example.seed)
    distance = np.where(example.distance >= 0, example.distance + (base - example.base), -1)
    return replace(example, base=base, distance=distance)


def build_arrays(split, count, *, wide=False):
    # Each graph uses exactly n rows and (H+1)*n labels on disk; padding only occurs per batch.
    index = np.empty((count, 8), dtype=np.float64)
    neighbors, weights, distances, parents = [], [], [], []
    node_offset = label_offset = 0
    original = (CachedGraphs(DEFAULT_CACHE, split, wide=False)
                if wide and (DEFAULT_CACHE / (split + ".npz")).exists() else None)
    for i in range(count):
        ex = (original[i] if original is not None and i < len(original)
              else make_example(split, SEED_START[split] + i))
        if wide:
            ex = with_wide_base(ex, split)
        n = len(ex.neighbors)
        index[i] = (node_offset, label_offset, n, ex.source, ex.base, ex.depth,
                    ex.revision_rate, ex.tie_fraction)
        neighbors.append(ex.neighbors)
        weights.append(ex.weights)
        distances.append(ex.distance.reshape(-1))
        parents.append(ex.parent_bits.reshape(-1))
        node_offset += n
        label_offset += (ex.depth + 1) * n
    return dict(index=index, neighbors=np.concatenate(neighbors), weights=np.concatenate(weights),
                distance=np.concatenate(distances), parent_bits=np.concatenate(parents))


class CachedGraphs(Dataset):
    """Only opens the one named split. Archives contain numeric arrays and JSON."""

    def __init__(self, cache_dir, split, *, wide=None):
        if split not in SEED_START:
            raise ValueError(f"unknown split {split!r}")
        self.path = Path(cache_dir) / (split + ".npz")
        with np.load(self.path, allow_pickle=False) as archive:
            self.meta = json.loads(str(archive["meta"]))
            arrays = {name: archive[name] for name in ARRAYS}
        self.split = split
        self.seed_start = SEED_START[split]
        is_wide = self.meta.get("format") == WIDE_FORMAT if wide is None else wide
        expected = dict(format=WIDE_FORMAT if is_wide else FORMAT, recipe="bands-b", split=split, seed_start=self.seed_start,
                        generator_sha256=generator_digest())
        if is_wide:
            expected["base_rule"] = WIDE_BASE_RULE
        if any(self.meta.get(k) != v for k, v in expected.items()):
            raise ValueError(f"incompatible cache metadata in {self.path}")
        if self.meta["payload_sha256"] != payload_digest(arrays):
            raise ValueError(f"cache checksum mismatch in {self.path}")
        self.index = arrays["index"]
        self.neighbors, self.weights = arrays["neighbors"], arrays["weights"]
        self.distance, self.parent_bits = arrays["distance"], arrays["parent_bits"]
        if self.index.shape != (self.meta["count"], 8) or len(self.index) == 0:
            raise ValueError(f"invalid graph index in {self.path}")
        last_node, last_label, n, _, _, h = self.index[-1, :6].astype(int)
        if (self.neighbors.shape != (last_node + n, NEIGHBOR_SLOTS)
                or self.weights.shape != self.neighbors.shape
                or self.distance.shape != (last_label + (h + 1) * n,)
                or self.parent_bits.shape != self.distance.shape):
            raise ValueError(f"incomplete graph data in {self.path}")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        row = self.index[i]
        node, label, n, source, base, depth = map(int, row[:6])
        end = label + n * (depth + 1)
        return Example(self.seed_start + i, source, base, depth, row[6], row[7],
                       self.neighbors[node:node+n], self.weights[node:node+n],
                       self.distance[label:end].reshape(depth+1, n),
                       self.parent_bits[label:end].reshape(depth+1, n))


@dataclass(frozen=True)
class GraphInputs:
    valid: torch.Tensor
    source: torch.Tensor
    base: torch.Tensor
    neighbors: torch.Tensor
    weights: torch.Tensor
    edge_mask: torch.Tensor

    def to(self, device):
        return GraphInputs(*(getattr(self, f.name).to(device) for f in fields(self)))


@dataclass(frozen=True)
class Batch:
    inputs: GraphInputs
    depth: torch.Tensor
    revision_rate: torch.Tensor
    tie_fraction: torch.Tensor
    seeds: torch.Tensor
    distance: torch.Tensor
    reached: torch.Tensor
    parents: torch.Tensor

    def to(self, device):
        return Batch(*(getattr(self, f.name).to(device) for f in fields(self)))

    def target(self, t):
        """Return round-t labels. Individual graphs have terminal labels after their own H."""
        if isinstance(t, torch.Tensor) and t.ndim == 1:
            row = torch.arange(len(self.depth), device=self.depth.device)
            index = torch.minimum(t.to(self.depth), self.depth)
            return self.distance[index, row], self.reached[index, row], self.parents[index, row]
        if int(t) < 0:
            raise ValueError("round must be nonnegative")
        t = min(int(t), len(self.distance) - 1)
        return self.distance[t], self.reached[t], self.parents[t]


def collate(examples):
    b = len(examples)
    n = max(len(ex.neighbors) for ex in examples)
    steps = 1 + max(ex.depth for ex in examples)
    valid = np.zeros((b, n), dtype=bool)
    source = np.zeros((b, n), dtype=bool)
    neighbors = np.zeros((b, n, NEIGHBOR_SLOTS), dtype=np.int64)
    weights = np.zeros_like(neighbors)
    distances = np.full((steps, b, n), -1, dtype=np.float32)
    masks = np.zeros((steps, b, n), dtype=np.uint8)
    for i, ex in enumerate(examples):
        size = len(ex.neighbors)
        valid[i, :size] = True
        source[i, ex.source] = True
        neighbors[i, :size] = np.maximum(ex.neighbors, 0)
        weights[i, :size] = ex.weights
        stop = ex.depth + 1
        distances[:stop, i, :size] = ex.distance
        distances[stop:, i, :size] = ex.distance[-1]
        masks[:stop, i, :size] = ex.parent_bits
        masks[stop:, i, :size] = ex.parent_bits[-1]
    reach = distances >= 0
    distances[~reach] = 0.0
    parents = (masks[..., None] & (1 << np.arange(NEIGHBOR_SLOTS, dtype=np.uint8))) != 0
    inputs = GraphInputs(torch.from_numpy(valid), torch.from_numpy(source),
                         torch.tensor([ex.base for ex in examples], dtype=torch.float32),
                         torch.from_numpy(neighbors), torch.from_numpy(weights), torch.from_numpy(weights != 0))
    return Batch(inputs, torch.tensor([ex.depth for ex in examples]),
                 torch.tensor([ex.revision_rate for ex in examples], dtype=torch.float32),
                 torch.tensor([ex.tie_fraction for ex in examples], dtype=torch.float32),
                 torch.tensor([ex.seed for ex in examples]), torch.from_numpy(distances),
                 torch.from_numpy(reach), torch.from_numpy(parents))


def prepare_split(cache_dir, split, count, *, wide=False):
    if not 1 <= count <= 1_000_000:
        raise ValueError("each split must have 1..1,000,000 graphs within its reserved seed range")
    cache_dir = Path(cache_dir)
    if cache_dir.resolve() == (DEFAULT_CACHE if wide else WIDE_CACHE).resolve():
        raise ValueError("this directory is reserved for the other cache profile")
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / (split + ".npz")
    if not target.exists():
        for name in SEED_START:
            existing = cache_dir / (name + ".npz")
            if existing.exists():
                with np.load(existing, allow_pickle=False) as archive:
                    if json.loads(str(archive["meta"])).get("format") != (WIDE_FORMAT if wide else FORMAT):
                        raise ValueError(f"incompatible cache metadata in {existing}")
        arrays = build_arrays(split, count, wide=wide)
        meta = dict(format=WIDE_FORMAT if wide else FORMAT, split=split, recipe="bands-b", count=count,
                    seed_start=SEED_START[split], seed_last=SEED_START[split] + count - 1,
                    generator_sha256=generator_digest(), payload_sha256=payload_digest(arrays))
        if wide:
            meta["base_rule"] = WIDE_BASE_RULE
        with tempfile.NamedTemporaryFile(dir=cache_dir, delete=False) as handle:
            temp = Path(handle.name)
        try:
            with temp.open("wb") as stream:
                np.savez_compressed(stream, **arrays, meta=json.dumps(meta, sort_keys=True))
            # Atomic publish without overwriting a concurrent build.
            try:
                if os.name == "nt":
                    os.rename(temp, target)
                else:
                    os.link(temp, target)
            except FileExistsError:
                pass
        finally:
            temp.unlink(missing_ok=True)
    result = CachedGraphs(cache_dir, split, wide=wide)
    if len(result) != count:
        raise ValueError(f"{target} contains {len(result)} graphs, requested {count}; use a separate cache directory")
    return result.meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", "--out", type=Path)
    parser.add_argument("--wide", action="store_true", help="sample independent bases through 115 in a separate cache")
    parser.add_argument("--splits", nargs="+", choices=SEED_START, default=list(SEED_START))
    parser.add_argument("--train-count", type=int, default=20_000)
    parser.add_argument("--val-count", type=int, default=1_000)
    parser.add_argument("--test-count", type=int, default=500)
    parser.add_argument("--size", metavar="SPLIT=N", action="append", default=[])
    args = parser.parse_args()
    sizes = dict.fromkeys(SEED_START, args.test_count)
    sizes.update(train=args.train_count, val_id=args.val_count)
    for override in args.size:
        name, sep, raw = override.partition("=")
        if name not in sizes or not sep:
            parser.error("--size requires a known split and a count, e.g. --size sparse=100")
        sizes[name] = int(raw)
    for split in args.splits:
        cache = args.cache if args.cache is not None else (WIDE_CACHE if args.wide else DEFAULT_CACHE)
        print(json.dumps(prepare_split(cache, split, sizes[split], wide=args.wide), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
