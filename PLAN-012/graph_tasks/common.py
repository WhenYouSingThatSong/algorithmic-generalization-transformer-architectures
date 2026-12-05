from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Graph:
    neighbors: Tensor  # [batch, nodes, degree]; padding has weight zero
    weights: Tensor
    initial: Tensor    # initial node symbols
    fixed: Tensor      # immutable sources or color clues
    priority: Tensor   # random per-node priority for coloring, zero for paths

    def gather(self, x: Tensor) -> Tensor:
        rows = torch.arange(x.size(0), device=x.device)[:, None, None]
        return x[rows, self.neighbors]

    def decode(self, logits: Tensor) -> Tensor:
        return torch.where(self.fixed, self.initial, logits.argmax(-1))


@dataclass(frozen=True)
class Instance:
    graph: Graph
    solution: Tensor       # final distances or one valid coloring, for evaluation
    trace: Tensor | None   # canonical synchronous labels exist only for paths


def ratio(correct: int, total: int):
    return correct / total if total else None
