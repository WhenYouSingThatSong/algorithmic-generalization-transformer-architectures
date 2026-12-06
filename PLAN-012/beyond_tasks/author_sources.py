"""Use the PAL generator and Kohli relation facts without exposing oracle traces to MR."""
import ast
from contextlib import redirect_stdout
from functools import lru_cache
import os
from pathlib import Path
import sys

import numpy as np
import torch
from tqdm.auto import tqdm

from author_c.prepare import HERE, KG_FILE, blob_id
from .tasks import Batch, World


def data_root():
    return Path(os.environ.get("PLAN012_AUTHOR_DATA", HERE / "data"))


@lru_cache(maxsize=None)
def pal_generator(modulus):
    source = data_root() / "pal" / "src"
    if not (source / "cot/data/data_processing.py").is_file():
        raise FileNotFoundError("Prepare PAL with: python PLAN-012/author_c/prepare.py poly")
    sys.path.insert(0, str(source))
    try:
        from cot.data.data_processing import Polynomial
    finally:
        sys.path.remove(str(source))
    return Polynomial(mod=modulus, save_dir=source, cot=True)


def polynomial_batch(world, lengths, rng):
    generator = pal_generator(world.transitions.size(0))
    draws = np.random.default_rng(torch.randint(2**31, (), generator=rng).item())
    tokens = torch.full((len(lengths), int(lengths.max())), world.symbols, dtype=torch.long)
    trace = torch.full_like(tokens, -1)
    for n in lengths.unique().tolist():
        rows = lengths == n
        data = generator.generate_fixed_len_data(n, int(rows.sum()), draws)
        tokens[rows, :n] = torch.from_numpy(data[:, 1:n+1]).long()
        trace[rows, :n] = torch.from_numpy(data[:, n+2:]).long()
    return Batch(tokens, lengths, trace)


def kohli_world(entities, relations, degree, seed):
    # The upstream script generates *all* datasets at import time. Isolate its
    # pinned, unchanged build_atomic function so this call builds only one world.
    path = data_root() / "kohli/getNhopfact.py"
    if not path.is_file() or blob_id(path) != KG_FILE:
        raise ValueError("Prepare the pinned KG source with: python PLAN-012/author_c/prepare.py kg")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "build_atomic")
    namespace = {"np": np, "tqdm": tqdm}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    with redirect_stdout(sys.stderr):
        nodes, rels, facts = namespace["build_atomic"](entities, relations, degree, seed)
    node_ids = {name: i for i, name in enumerate(nodes)}
    rel_ids = {name: i for i, name in enumerate(rels)}
    transitions = torch.zeros(entities, relations, dtype=torch.long)
    outgoing = [[] for _ in nodes]
    for h, r, t in facts:
        src, op = node_ids[h], rel_ids[r]
        transitions[src, op] = node_ids[t]
        outgoing[src].append(op)
    return World(transitions, torch.tensor(outgoing), operator_offset=entities, source="kohli")
