from dataclasses import dataclass

import torch
from torch import nn

from .common import Graph


@dataclass(frozen=True)
class ModelConfig:
    width: int = 64
    heads: int = 4
    continuous_gradient: str = "full"

    def validate(self):
        if self.width < 1 or self.heads < 1 or self.width % self.heads:
            raise ValueError("width and heads must be positive, with width divisible by heads.")
        if self.continuous_gradient not in ("full", "detach"):
            raise ValueError("continuous_gradient must be full or detach.")


class GraphLoop(nn.Module):
    """Each node attends to itself and all adjacent nodes, synchronously once per round."""
    def __init__(self, task, cfg: ModelConfig):
        super().__init__()
        cfg.validate()
        d = cfg.width
        self.gradient = cfg.continuous_gradient
        input_symbols = task.vocab + 1 if task.kind == "coloring" else task.vocab
        self.value = nn.Embedding(input_symbols, d)
        self.fixed_role = nn.Embedding(2, d)
        self.priority = nn.Linear(1, d, bias=False)
        self.edge = nn.Embedding(task.edge_max + 1, d)
        self.norm = nn.LayerNorm(d)
        self.attention = nn.MultiheadAttention(d, cfg.heads, batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.out_norm = nn.LayerNorm(d)
        self.readout = nn.Linear(d, task.vocab)

    def step(self, graph, x, edge, padding):
        b, n, d = x.shape
        node = self.norm(x)
        messages = graph.gather(node) + edge
        keys = torch.cat((node.unsqueeze(2), messages), dim=2).flatten(0, 1)
        query = node.reshape(b * n, 1, d)
        update, _ = self.attention(query, keys, keys, key_padding_mask=padding, need_weights=False)
        state = x + update.reshape(b, n, d)
        return self.out_norm(state + self.ffn(state))

    def forward(self, graph: Graph, rounds, channel, intervention=None, start=None):
        if channel not in ("discrete", "continuous") or rounds < 1:
            raise ValueError("Use discrete or continuous and at least one round.")
        anchor = self.fixed_role(graph.fixed.long()) + self.priority(graph.priority.unsqueeze(-1))
        initial = self.value(graph.initial)
        carry = initial if start is None else self.value(torch.where(graph.fixed, graph.initial, start))
        edge = self.edge(graph.weights)
        visible_self = torch.zeros_like(graph.fixed[..., None])
        padding = torch.cat((visible_self, graph.weights == 0), dim=-1).flatten(0, 1)
        outputs = []
        for t in range(1, rounds + 1):
            write = self.step(graph, anchor + carry, edge, padding)
            logits = self.readout(write)
            outputs.append(logits)
            if t == rounds:
                break
            swap = None
            inject = intervention is not None and t == intervention.after_round
            if channel == "discrete" or inject:
                ids = graph.decode(logits)
                if inject:
                    swap = intervention.plan(ids)
            if channel == "discrete":
                carry = self.value(ids if swap is None else swap.replace(ids))
            else:
                carry = write.detach() if self.gradient == "detach" else write
                if swap is not None:
                    carry = swap.replace(carry)
            carry = torch.where(graph.fixed[..., None], initial, carry)
        return torch.stack(outputs)
