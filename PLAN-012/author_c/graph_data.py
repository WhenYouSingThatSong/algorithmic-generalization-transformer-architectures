from pathlib import Path
import tarfile

import numpy as np
import torch

from graph_tasks.common import Graph


class BellmanFord:
    def __init__(self, directory, split):
        with np.load(Path(directory) / f"{split}.npz", allow_pickle=False) as data:
            self.fields = {key: torch.from_numpy(data[key]) for key in data.files}

    def __len__(self):
        return len(self.fields["source"])

    def batch(self, indices, device):
        return {k: v[indices].to(device) for k, v in self.fields.items()}


class ThreeColor:
    """The positive DIMACS instances of a single original RUN-CSP archive."""
    def __init__(self, path):
        graphs = []
        with tarfile.open(path, "r|bz2") as archive:
            for member in archive:
                parts = Path(member.name).parts
                if not member.isfile() or len(parts) < 2 or parts[-2] != "positive" or not member.name.endswith(".dimacs"):
                    continue
                edges = []
                n = expected = None
                for line in archive.extractfile(member):
                    fields = line.split()
                    if fields[:1] == [b"p"]:
                        n, expected = map(int, fields[2:4])
                    elif fields[:1] == [b"e"]:
                        edges.append((int(fields[1]) - 1, int(fields[2]) - 1))
                if n is None or not edges or len(edges) != expected:
                    raise ValueError(f"Invalid coloring instance {member.name}")
                edges = torch.tensor(edges, dtype=torch.long).T.contiguous()
                if edges.min() < 0 or edges.max() >= n or (edges[0] == edges[1]).any():
                    raise ValueError(f"Invalid vertex in {member.name}")
                graphs.append((member.name, n, edges))
        if not graphs:
            raise ValueError(f"No positive DIMACS graphs in {path}")
        self.graphs = sorted(graphs, key=lambda g: g[0])
        self.n = self.graphs[0][1]
        if any(n != self.n for _, n, _ in self.graphs):
            raise ValueError("Use a RUN-CSP archive with a single graph size.")

    def __len__(self):
        return len(self.graphs)

    def batch(self, indices, device):
        adj = torch.zeros(len(indices), self.n, self.n, dtype=torch.bool)
        for row, idx in enumerate(indices):
            u, v = self.graphs[idx][2]
            adj[row, u, v] = adj[row, v, u] = True
        return {"weights": adj.to(device)}


def as_graph(weights, fixed, initial, priority):
    # GraphLoop's self attention is always available, including for isolated vertices.
    degree = max(1, int((weights != 0).sum(-1).max()))
    edge, neighbors = weights.topk(degree, dim=-1)
    return Graph(neighbors, edge, initial, fixed, priority)
