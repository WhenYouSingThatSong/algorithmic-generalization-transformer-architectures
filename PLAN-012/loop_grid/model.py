"""A tied encoder with two explicit feedback paths and immutable graph inputs."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
import yaml

from Simtransformer.simtransformer.model_base import TransformerEncoder
from Simtransformer.simtransformer.utils import EasyDict

from .config import ModelConfig, TaskConfig


BASE_ENCODER = (Path(__file__).resolve().parents[2] / "experiments" / "configs"
                / "C0-M4-Nodes32-ADD-L4H16D384-DeBERTa" / "model_config.yaml")


class LoopModel(nn.Module):
    def __init__(self, task: TaskConfig, cfg: ModelConfig):
        super().__init__()
        self.gradient = cfg.continuous_gradient
        d = cfg.hidden_size
        self.carry_size = d if cfg.continuous_carry_size == "full" else cfg.continuous_carry_size
        base = yaml.safe_load(BASE_ENCODER.read_text(encoding="utf-8"))
        base.update(hidden_size=d, num_layers=cfg.num_layers, num_heads=cfg.num_heads,
                    relpos_embed_size=d, resid_pdrop=cfg.dropout, attn_pdrop=cfg.dropout)
        self.encoder = TransformerEncoder(EasyDict(base))
        self.address = nn.Embedding(task.slots + 1, d, padding_idx=task.slots)
        self.parent_roles = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(2))
        self.edge_costs = nn.ModuleList(
            nn.Embedding(task.edge_max + 2, d, padding_idx=task.edge_max + 1) for _ in range(2)
        )
        self.value = nn.Embedding(task.empty + 1, d)
        self.readout = nn.Linear(d, task.empty + 1)

    def anchor(self, graph):
        slots = torch.arange(graph.initial.size(1), device=graph.initial.device)
        anchor = self.address(slots)
        for i, (role, cost) in enumerate(zip(self.parent_roles, self.edge_costs)):
            anchor = anchor + role(self.address(graph.parents[..., i])) + cost(graph.weights[..., i])
        return anchor

    def handoff(self, hidden, logits, channel, swap=None, teacher_ids=None):
        if channel == "discrete":
            ids = logits.argmax(dim=-1) if teacher_ids is None else teacher_ids
            return self.value(ids if swap is None else swap.replace(ids))
        if channel == "continuous":
            carry = hidden.detach() if self.gradient == "detach" else hidden
            return carry if swap is None else swap.replace(carry)
        raise ValueError(f"Unknown feedback channel: {channel}")

    def forward(self, graph, rounds, channel, swap=None, teacher_targets=None):
        if channel not in ("discrete", "continuous"):
            raise ValueError(f"Unknown feedback channel: {channel}")
        if swap is not None and not 1 <= swap.after_round < rounds:
            raise ValueError("A swap requires a following round.")
        if teacher_targets is not None and (not self.training or channel != "discrete"):
            raise ValueError("Teacher forcing is available only during discrete training.")
        anchor = self.anchor(graph)
        initial = self.value(graph.initial)
        sources = (graph.layer == 0)[None, :, None]
        carry = initial
        outputs = []
        for t in range(1, rounds + 1):
            hidden = self.encoder(anchor + carry)
            if channel == "continuous" and self.carry_size < hidden.size(-1):
                # Readout and next round see the very same restricted write.
                hidden = F.pad(hidden[..., :self.carry_size], (0, hidden.size(-1) - self.carry_size))
            logits = self.readout(hidden)
            outputs.append(logits)
            if t < rounds:
                event = swap if swap is not None and t == swap.after_round else None
                teacher_ids = None if teacher_targets is None else teacher_targets[t - 1]
                carry = self.handoff(hidden, logits, channel, event, teacher_ids)
                carry = torch.where(sources, initial, carry)
        return torch.stack(outputs)
