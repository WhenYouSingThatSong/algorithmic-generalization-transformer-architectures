from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    mode: str = "mr"
    width: int = 256
    heads: int = 2
    layers: int = 3

    def __post_init__(self):
        if self.mode not in ("mr", "dr"):
            raise ValueError("mode must be mr or dr")
        if min(self.width, self.heads, self.layers) < 1 or self.width % self.heads:
            raise ValueError("Use positive dimensions and a width divisible by the number of heads.")


class CausalBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.width
        self.heads = cfg.heads
        self.attn_norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp_norm = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))

    def forward(self, x, allowed):
        b, n, d = x.shape
        q, k, v = self.qkv(self.attn_norm(x)).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        update = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, is_causal=allowed is None)
        x = x + self.proj(update.transpose(1, 2).reshape(b, n, d))
        return x + self.mlp(self.mlp_norm(x))


class BeyondLoop(nn.Module):
    """Shared causal GPT-2 stack; output logits cover the entire mode-specific vocabulary."""

    def __init__(self, symbols, cfg):
        super().__init__()
        self.mode = cfg.mode
        self.pad = symbols
        self.eq = symbols + 1 if self.mode == "mr" else None
        vocab = symbols + (2 if self.mode == "mr" else 1)
        self.embedding = nn.Embedding(vocab, cfg.width)
        self.blocks = nn.ModuleList(CausalBlock(cfg) for _ in range(cfg.layers))
        self.final_norm = nn.LayerNorm(cfg.width)
        self.readout = nn.Linear(cfg.width, vocab, bias=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)
        for block in self.blocks:
            for projection in (block.proj, block.mlp[-1]):
                nn.init.normal_(projection.weight, std=0.02 / math.sqrt(2 * cfg.layers))
        if self.mode == "dr":
            self.readout.weight = self.embedding.weight

    def forward(self, tokens, lengths, rounds=None, *, intervention=None, return_states=False,
                return_eq=False):
        if return_eq and (return_states or self.mode != "mr"):
            raise ValueError("Use return_eq alone for MR.")
        if rounds is not None and rounds < 1:
            raise ValueError("rounds must be positive")
        if intervention is not None and self.mode != "mr":
            raise ValueError("State substitution is implemented for MR only.")
        rows = torch.arange(tokens.size(0), device=tokens.device)
        sequence = F.pad(tokens, (0, 1), value=self.pad)
        allowed = None
        if self.mode == "mr":
            sequence[rows, lengths] = self.eq
            embedded = self.embedding(sequence)
            state = torch.zeros_like(embedded)
            passes = int(lengths.max()) if rounds is None else rounds
        else:
            if rounds is None:
                raise ValueError("DR requires an explicit recurrence budget.")
            pos = torch.arange(sequence.size(1), device=tokens.device)
            causal = pos[:, None] >= pos[None, :]
            allowed = causal & (pos < lengths[:, None])[:, None, None, :]
            state = self.embedding(sequence)
            passes = rounds

        snapshots = []
        active_rounds = lengths if rounds is None else torch.full_like(lengths, rounds)
        for t in range(passes):
            update = state + embedded if self.mode == "mr" else state
            for block in self.blocks:
                update = block(update, allowed)
            if self.mode == "mr":
                update = self.final_norm(update)
                # In a mixed-length training batch each example stops after its own n passes.
                if rounds is None:
                    update = torch.where((lengths > t)[:, None, None], update, state)
            state = update
            if return_states:
                snapshots.append(state)  # natural write, before the optional exchange
            if return_eq:
                snapshots.append(state[rows, lengths])
            if isinstance(intervention, dict):
                if t + 1 in intervention:
                    state = intervention[t + 1].apply(state, active_rounds, self.readout)
            elif intervention is not None and t + 1 == intervention.after_round:
                state = intervention.apply(state, active_rounds, self.readout)
        answer = state[rows, lengths] if self.mode == "mr" else self.final_norm(state[:, -1])
        logits = self.readout(answer)
        return (logits, torch.stack(snapshots)) if return_states or return_eq else logits
