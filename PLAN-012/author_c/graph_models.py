import math

import torch
from torch import nn
from torch.nn import functional as F

from graph_tasks.coloring import Coloring
from graph_tasks.model import GraphLoop, NeighborhoodBlock
from .graph_data import as_graph


class FordLoop(NeighborhoodBlock):
    """One shared neighborhood Transformer per round, with decoded-only hints."""
    def __init__(self, cfg):
        super().__init__()
        d = cfg.width
        self.init_block(d, cfg.heads)
        self.extra = nn.ModuleList()
        for _ in range(1, cfg.layers):
            block = NeighborhoodBlock()
            block.init_block(d, cfg.heads)
            self.extra.append(block)
        self.input = nn.Linear(2, d)
        self.edge_value = nn.Linear(1, d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.edge_score = nn.Linear(1, 1)
        self.distance = nn.Linear(d, 1)
        self.reached = nn.Linear(d, 1)

    def forward(self, batch, rounds, intervention=None):
        w = batch["weights"]
        b, n, _ = w.shape
        idx = torch.arange(n, device=w.device).expand(b, n)
        source = idx == batch["source"][:, None]
        pos = idx.to(w.dtype) / n
        inputs = self.input(torch.stack((source.to(w.dtype), pos), -1))
        graph = as_graph(w, source, idx, pos)
        pad = F.pad(graph.weights == 0, (1, 0), value=False).flatten(0, 1)
        edge = self.edge_value(graph.weights[..., None])
        legal = (w != 0) | torch.eye(n, dtype=torch.bool, device=w.device)
        bias = self.edge_score(w[..., None]).squeeze(-1)
        h = torch.zeros_like(inputs)
        pointers, distances, masks = [], [], []
        for t in range(1, rounds + 1):
            h = self.local_update(graph, h + inputs, edge, pad)
            for block in self.extra:
                h = block.local_update(graph, h, edge, pad)
            scores = self.q(h) @ self.k(h).transpose(1, 2) / math.sqrt(h.size(-1)) + bias
            pointers.append(scores.masked_fill(~legal, torch.finfo(scores.dtype).min))
            distances.append(self.distance(h).squeeze(-1))
            masks.append(self.reached(h).squeeze(-1))
            if intervention is not None and t == intervention.after_round:
                h = intervention.apply(h, pointers[-1])
        return torch.stack(pointers), torch.stack(distances), torch.stack(masks)


def ford_step(model, batch, rounds, intervention=None):
    pointers, distances, reach = model(batch, rounds, intervention=intervention)
    # Hint zero describes the initial state; the first write is after one relaxation.
    last = batch["lengths"].long() - 1
    tick = torch.arange(1, rounds + 1, device=last.device)[:, None].minimum(last)
    row = torch.arange(len(last), device=last.device)[None, :]
    parent = batch["pi"][row, tick].long()
    reached = batch["reached"][row, tick]
    losses = [F.cross_entropy(pointers.flatten(0, 2), parent.flatten()),
              F.binary_cross_entropy_with_logits(reach, reached.float()),
              F.mse_loss(distances[reached], batch["d"][row, tick][reached]),
              F.cross_entropy(pointers[-1].flatten(0, 1), batch["parent"].long().flatten())]
    match = pointers[-1].argmax(-1) == batch["parent"]
    return sum(losses), match


def color_step(model, batch, rounds, priority):
    adj = batch["weights"]
    empty = torch.full_like(priority, 3, dtype=torch.long)
    graph = as_graph(adj.long(), torch.zeros_like(empty, dtype=torch.bool), empty, priority)
    logits = model(graph, rounds, "continuous")
    row, u, v = adj.triu(1).nonzero(as_tuple=True)
    probs = logits.softmax(-1)
    same = (probs[:, row, u] * probs[:, row, v]).sum(-1)
    # RUN-CSP averages clause negative log satisfaction then sums discounted rounds.
    discount = .95 ** torch.arange(rounds-1, -1, -1, device=logits.device, dtype=logits.dtype)
    loss = ((-(1 - same).clamp_min(1e-12).log()).mean(-1) * discount).sum()
    ids = logits[-1].argmax(-1)
    conflicts = torch.bincount(row[ids[row,u] == ids[row,v]], minlength=len(ids))
    return loss, conflicts == 0


def make_model(task, cfg):
    return FordLoop(cfg) if task == "bellman-ford" else GraphLoop(Coloring(), cfg)
