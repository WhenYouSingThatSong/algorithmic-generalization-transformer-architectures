from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class Batch:
    tokens: Tensor   # real inputs, then right padding; no intermediate answers appended
    lengths: Tensor  # n = 1 + number of operations
    trace: Tensor    # s_0 ... s_H, then -1

    @property
    def answers(self):
        return self.trace.gather(1, (self.lengths - 1).unsqueeze(1)).squeeze(1)


@dataclass
class World:
    transitions: Tensor  # [state, operator] -> next state
    allowed: Tensor      # [state, edge index] -> valid operator
    operator_offset: int
    source: str = "plan012"

    @property
    def symbols(self):
        return max(self.transitions.size(0), self.operator_offset + self.transitions.size(1))

    def sample(self, lengths, rng):
        if lengths.ndim != 1 or lengths.numel() == 0 or lengths.min().item() < 2:
            raise ValueError("Use a nonempty vector of real input lengths n >= 2.")
        if self.source == "pal":
            from .author_sources import polynomial_batch
            return polynomial_batch(self, lengths, rng)
        b, n = len(lengths), int(lengths.max())
        current = torch.randint(self.transitions.size(0), (b,), generator=rng)
        tokens = torch.full((b, n), self.symbols, dtype=torch.long)
        trace = torch.full_like(tokens, -1)
        tokens[:, 0] = trace[:, 0] = current
        for position in range(1, n):
            edge = torch.randint(self.allowed.size(1), (b,), generator=rng)
            operator = self.allowed[current, edge]
            current = self.transitions[current, operator]
            real = position < lengths
            tokens[real, position] = operator[real] + self.operator_offset
            trace[real, position] = current[real]
        return Batch(tokens, lengths, trace)
