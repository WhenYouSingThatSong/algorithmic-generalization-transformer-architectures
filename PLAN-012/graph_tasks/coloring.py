"""Connected planted k-colorable graphs. Every proper extension of the clues is valid."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .common import Graph, Instance, ratio


@dataclass(frozen=True)
class Coloring:
    colors: int = 3
    edge_probability: float = 0.25
    clue_fraction: float = 0.3
    kind = "coloring"
    edge_max = 1

    @property
    def vocab(self):
        return self.colors  # UNKNOWN is input-only

    def validate(self, size):
        if not 2 <= self.colors <= size or not 0 <= self.edge_probability <= 1 or not 0 <= self.clue_fraction < 1:
            raise ValueError("Need 2 <= colors <= nodes, edge_probability in [0,1], clue_fraction in [0,1).")

    def sample(self, size, rounds, batch_size, rng):
        self.validate(size)
        device = rng.device
        def random(*shape):
            return torch.rand(shape, generator=rng, device=device)

        # Balanced hidden classes; every non-root vertex has a possible earlier
        # parent of another color. Only the public edges and clues enter the model.
        order = random(batch_size, size).argsort(-1)
        palette = random(batch_size, self.colors).argsort(-1)
        ordered_colors = palette[:, torch.arange(size, device=device) % self.colors]
        solution = torch.empty_like(order).scatter_(1, order, ordered_colors)
        distinct = solution.unsqueeze(1) != solution.unsqueeze(2)
        upper = (random(batch_size, size, size) < self.edge_probability).triu(1) & distinct
        edges = upper | upper.transpose(1, 2)
        rows = torch.arange(batch_size, device=device)[:, None]
        earlier = torch.ones((size, size), dtype=torch.bool, device=device).tril(-1)
        permitted = earlier & (ordered_colors[:, :, None] != ordered_colors[:, None, :])
        parent_rank = random(batch_size, size, size).masked_fill(~permitted, -1).argmax(-1)[:, 1:]
        parent, child = order.gather(1, parent_rank), order[:, 1:]
        edges[rows, parent, child] = True
        edges[rows, child, parent] = True
        degree = int(edges.sum(-1).max())
        weights, neighbors = edges.long().topk(degree, dim=-1)
        clues = min(size - 1, int(size * self.clue_fraction))
        fixed = random(batch_size, size).argsort(-1) < clues
        initial = torch.where(fixed, solution, self.colors)
        graph = Graph(neighbors, weights, initial, fixed, random(batch_size, size))
        return Instance(graph, solution, None)

    def used_colors(self, graph, ids):
        counts = ids.new_zeros((*ids.shape, self.colors))
        counts.scatter_add_(-1, graph.gather(ids), graph.weights)
        return counts > 0

    def conflicts(self, graph, ids):
        return ((graph.gather(ids) == ids[..., None]) & (graph.weights != 0)).sum(-1)

    def loss(self, logits, instance):
        # Expected edge violations under independent categorical node predictions.
        g = instance.graph
        probs = logits.softmax(-1)
        clues = F.one_hot(g.initial.clamp_max(self.colors - 1), self.colors).to(probs.dtype)
        probs = torch.where(g.fixed[..., None], clues, probs)
        mutable_edge = (g.weights != 0) & ~(g.fixed[..., None] & g.gather(g.fixed))
        # Move rounds behind nodes for a single batched neighbor gather.
        p = probs.permute(1, 2, 0, 3)
        equal_prob = (p.unsqueeze(2) * g.gather(p)).sum(-1)
        return equal_prob[mutable_edge].mean()

    def donor_ok(self, instance, t, ids, rows, slots, options):
        used = self.used_colors(instance.graph, ids)[rows, slots]
        old = ids[rows, slots, None]
        return ~used.gather(1, old) & used.gather(1, options)

    def round_counts(self, instance, t, ids, prev, *, node_conflicts=None):
        g = instance.graph
        nconf = self.conflicts(g, ids) if node_conflicts is None else node_conflicts
        return dict(edges=int(g.weights.sum().item()) // 2, conflicts=int(nconf.sum().item()) // 2,
                    nodes=ids.numel(), conflicted_nodes=(nconf > 0).sum().item(),
                    graphs=ids.size(0), legal_graphs=(nconf == 0).all(-1).sum().item())

    def scores(self, c):
        return dict(conflict_edge_rate=ratio(c["conflicts"], c["edges"]),
                    conflicted_node_rate=ratio(c["conflicted_nodes"], c["nodes"]),
                    conflicts_per_graph=ratio(c["conflicts"], c["graphs"]),
                    conflict_free_graph_rate=ratio(c["legal_graphs"], c["graphs"]))
