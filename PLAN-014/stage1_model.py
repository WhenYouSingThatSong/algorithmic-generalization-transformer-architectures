"""Clean, weight-tied local graph Transformer for PLAN-014."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


DISTANCE_SCALE = 100.0
DISTANCE_BETA = 0.5 / DISTANCE_SCALE
DISTANCE_CLASSES = 144


@dataclass(frozen=True)
class ModelConfig:
    arm: str = "C"
    dist_enc: str | None = None
    layers_per_round: int = 1
    d_model: int = 256
    n_heads: int = 4
    ffn_mult: int = 4
    feedback_grad: str = "detach"
    fourier_max_frequency: float = 8.0
    nonnegative_output: bool = True
    distance_clamp_grad: str = "ste"
    readout_scale: float = 1.
    distance_head_type: str = "regression"
    num_distance_classes: int = DISTANCE_CLASSES
    classification_channel: str = "codebook"

    @classmethod
    def from_checkpoint(cls, config):
        # Older checkpoints scored the raw head before clamping its feedback.
        return cls(**{"nonnegative_output": False, "distance_clamp_grad": "hard",
                      "feedback_grad": "ste", "num_distance_classes": 128,
                      "classification_channel": "scalar", "dist_enc": "scalar", **config})

    def __post_init__(self):
        codebook = self.distance_head_type == "classification" and self.classification_channel == "codebook"
        if self.dist_enc is None:
            object.__setattr__(self, "dist_enc", "scalar_fourier" if codebook else "scalar")
        if self.arm not in ("A", "C0", "C") or self.dist_enc not in ("scalar", "scalar_fourier"):
            raise ValueError("use A, C0 or C with scalar or scalar_fourier")
        if self.classification_channel not in ("codebook", "scalar"):
            raise ValueError("classification_channel must be codebook or scalar")
        if self.arm == "C0" and not codebook:
            raise ValueError("C0 requires a classification codebook")
        if codebook and self.dist_enc != "scalar_fourier":
            raise ValueError("the classification codebook requires scalar_fourier")
        if type(self.num_distance_classes) is not int or self.num_distance_classes < 2:
            raise ValueError("num_distance_classes must be an integer >= 2")
        if self.layers_per_round not in (1, 2):
            raise ValueError("layers_per_round must be 1 or 2")
        if min(self.d_model, self.n_heads, self.ffn_mult) < 1 or self.d_model % self.n_heads:
            raise ValueError("positive dimensions and d_model divisible by n_heads are required")
        if self.feedback_grad not in ("ste", "detach"):
            raise ValueError("feedback_grad must be ste or detach")
        if not math.isfinite(self.fourier_max_frequency) or self.fourier_max_frequency <= 0:
            raise ValueError("fourier_max_frequency must be finite and positive")
        if self.distance_clamp_grad not in ("ste", "hard"):
            raise ValueError("distance_clamp_grad must be ste or hard")
        if self.readout_scale not in (1., DISTANCE_SCALE):
            raise ValueError("readout_scale must be 1 or 100")
        if self.distance_head_type not in ("regression", "classification"):
            raise ValueError("distance_head_type must be regression or classification")
        if self.distance_head_type == "classification" and self.readout_scale != 1.:
            raise ValueError("classification uses integer classes in raw units and requires readout_scale=1")


@dataclass
class RoundOutput:
    distance: torch.Tensor
    reach_logit: torch.Tensor
    pred_logits: torch.Tensor
    pred_prob: torch.Tensor
    self_attention: torch.Tensor   # Final local layer, averaged across heads [B,N].
    state: tuple
    distance_logits: torch.Tensor | None = None


def distance_decision(output):
    logits = getattr(output, "distance_logits", None)
    return logits.argmax(dim=-1) if logits is not None else output.distance.round()


def _gather_nodes(values, indices):
    b, n, d = values.shape
    return values.reshape(b * n, d).index_select(0, indices.reshape(-1)).reshape(*indices.shape, d)


class LocalBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.heads, self.head_dim = cfg.n_heads, d // cfg.n_heads
        self.ln_attn = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.edge_score = nn.Linear(d, self.heads, bias=False)
        self.edge_value = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, d)
        self.ln_ff = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, cfg.ffn_mult * d), nn.GELU(),
                                nn.Linear(cfg.ffn_mult * d, d))
        self.attn_gate = nn.Parameter(torch.zeros(d))
        self.ff_gate = nn.Parameter(torch.zeros(d))

    def forward(self, nodes, indices, edge_types, mask, edge_embeddings):
        b, n, k = indices.shape
        q, key, value = self.qkv(self.ln_attn(nodes)).chunk(3, dim=-1)
        keys = _gather_nodes(key, indices).reshape(b, n, k, self.heads, self.head_dim)
        query = q.reshape(b, n, 1, self.heads, self.head_dim)
        scores = (query * keys).sum(-1) * (self.head_dim ** -0.5)
        scores = scores + F.embedding(edge_types, self.edge_score(edge_embeddings))
        scores = scores.masked_fill(~mask.unsqueeze(-1), torch.finfo(scores.dtype).min)
        attention = scores.softmax(dim=2)
        values = _gather_nodes(value, indices)
        values = values + F.embedding(edge_types, self.edge_value(edge_embeddings))
        values = values.reshape(b, n, k, self.heads, self.head_dim)
        message = (attention.unsqueeze(-1) * values).sum(dim=2).reshape(b, n, -1)
        nodes = nodes + self.attn_gate.sigmoid() * self.out(message)
        nodes = nodes + self.ff_gate.sigmoid() * self.ff(self.ln_ff(nodes))
        return nodes, attention[:, :, 0].mean(dim=-1)


class LoopModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.uses_codebook = (config.distance_head_type == "classification"
                              and config.classification_channel == "codebook")
        d = config.d_model
        bands = torch.tensor([0.125, 0.25, 0.5, 1.0]) * config.fourier_max_frequency
        self.register_buffer("frequencies", 2 * math.pi * bands)
        features = 1 if config.dist_enc == "scalar" else 1 + 2 * len(self.frequencies)
        self.distance_in = nn.Linear(features, d)
        self.unreached_emb = nn.Parameter(torch.empty(d))
        self.source_emb = nn.Parameter(torch.empty(d))
        self.reach_in = nn.Linear(1, d)
        self.edge_emb = nn.Embedding(5, d)  # Actual edge weights 1 through 5.
        self.self_edge_emb = nn.Parameter(torch.empty(1, d))
        for param in (self.unreached_emb, self.source_emb, self.self_edge_emb):
            nn.init.normal_(param, std=0.1)
        if config.arm == "C" and not self.uses_codebook:
            self._init_hidden(d)  # Preserve historical scalar-model initialization.
        self.layers = nn.ModuleList(LocalBlock(config) for _ in range(config.layers_per_round))
        self.output_norm = nn.LayerNorm(d)
        # Decode directly in integer-distance units. An unconstrained MLP
        # can fit a wide output range without a fixed gain on the feedback Jacobian.
        self.distance_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.reach_head = nn.Linear(d, 1)
        dp = d // config.n_heads
        self.pred_q = nn.Linear(d, dp)
        self.pred_k = nn.Linear(d, dp)
        self.pred_edge = nn.Linear(d, 1, bias=False)
        if config.distance_head_type == "classification":
            # Initialize the replacement only after drawing every shared parameter, so
            # same-seed comparisons preserve the trunk and the two auxiliary heads.
            self.distance_head[-1] = nn.Linear(d, config.num_distance_classes)
            self.register_buffer("distance_classes", torch.arange(config.num_distance_classes), persistent=False)
        if self.uses_codebook:
            self.register_buffer("distance_codebook", self._distance_features(self.distance_classes.float()))
            if config.arm == "C":
                self._init_hidden(d)  # All three codebook arms have identical shared initialization.

    def _init_hidden(self, d):
        self.hidden_in = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d, bias=False))
        self.hidden_gate = nn.Linear(d, d)

    def _distance_features(self, d):
        features = d.unsqueeze(-1) / DISTANCE_SCALE
        if self.config.dist_enc == "scalar_fourier":
            angles = features * self.frequencies
            features = torch.cat((features, angles.sin(), angles.cos()), dim=-1)
        return features

    def fields_from_distance(self, distance, reached=None):
        """Encode integer truth/interventions in the same fixed coordinates as feedback."""
        if reached is not None:
            distance = torch.where(reached.bool(), distance, 0)
        if not self.uses_codebook:
            return distance
        k = self.config.num_distance_classes
        if ((distance != distance.round()) | (distance < 0) | (distance >= k)).any():
            raise ValueError(f"codebook fields require integer distances in [0,{k - 1}]")
        return F.embedding(distance.long(), self.distance_codebook)

    def initial_state(self, inputs):
        d = torch.where(inputs.source, inputs.base[:, None], 0.)
        h = d.new_zeros((*d.shape, self.config.d_model))
        return self.fields_from_distance(d), inputs.source.to(d.dtype), h

    def _layout(self, inputs):
        b, n = inputs.valid.shape
        own = torch.arange(n, device=inputs.valid.device).expand(b, -1)
        offset = torch.arange(b, device=own.device)[:, None, None] * n
        nbr = torch.where(inputs.edge_mask, inputs.neighbors, 0)
        indices = torch.cat((own.unsqueeze(-1), nbr), dim=2) + offset
        weights = torch.where(inputs.edge_mask, inputs.weights, 0)
        edge_types = torch.cat((torch.zeros_like(own).unsqueeze(-1), weights), dim=2)
        mask = torch.cat((inputs.valid.unsqueeze(-1), inputs.edge_mask), dim=2)
        return indices, edge_types, mask, self.fields_from_distance(inputs.base).unsqueeze(1)

    def _step(self, inputs, state, layout):
        d, r, h = state
        valid = inputs.valid
        indices, edge_types, mask, anchor = layout
        r = torch.where(inputs.source, 1., r).masked_fill(~valid, 0.)
        reach = r.unsqueeze(-1)
        src = inputs.source.unsqueeze(-1) if self.uses_codebook else inputs.source
        d = torch.where(src, anchor, d)
        if self.uses_codebook:
            features = torch.where(reach != 0, d, 0.)
        else:
            features = self._distance_features(torch.where(r != 0, d, 0.))
        nodes = reach * self.distance_in(features) + (1 - reach) * self.unreached_emb
        nodes = nodes + self.reach_in(reach) + inputs.source.unsqueeze(-1) * self.source_emb
        if self.config.arm == "C":
            nodes = nodes + self.hidden_in(h)
        prior = nodes
        embeddings = torch.cat((self.self_edge_emb, self.edge_emb.weight))
        for layer in self.layers:
            nodes, self_attn = layer(nodes, indices, edge_types, mask, embeddings)
        nodes = self.output_norm(nodes).masked_fill(~valid.unsqueeze(-1), 0.)
        if self.config.arm == "C":
            gate = self.hidden_gate(nodes).sigmoid()
            hidden = torch.lerp(h, nodes, gate).masked_fill(~valid.unsqueeze(-1), 0.)
        else:
            hidden = torch.zeros_like(nodes)

        readout = self.distance_head(nodes)
        distance_logits = None
        if self.config.distance_head_type == "classification":
            distance_logits = readout.masked_fill(~valid.unsqueeze(-1), 0.)
            probability = distance_logits.softmax(dim=-1, dtype=torch.float32)
            distance = (probability * self.distance_classes).sum(-1).to(readout.dtype).masked_fill(~valid, 0.)
        else:
            distance = readout.squeeze(-1)
            if self.config.readout_scale != 1.:
                distance = distance * self.config.readout_scale
            distance = distance.masked_fill(~valid, 0.)
            if self.config.nonnegative_output:
                bounded = distance.clamp_min(0)
                if self.config.distance_clamp_grad == "ste":
                    # Preserve the exact bounded forward value and pass the raw head's gradient.
                    distance = bounded.detach() + (distance - distance.detach())
                else:
                    distance = bounded
        logits = self.reach_head(nodes).squeeze(-1).masked_fill(~valid, 0.)
        r_prob = logits.sigmoid()
        if self.uses_codebook:
            if self.config.arm == "A":
                d_fb = F.embedding(distance_logits.argmax(-1), self.distance_codebook)
            if self.config.arm != "A" or self.config.feedback_grad == "ste":
                # The sum is exact for one-hot p even when CUDA matmul uses TF32.
                soft = (probability.unsqueeze(-1) * self.distance_codebook).sum(dim=-2)
                d_fb = d_fb + (soft - soft.detach()) if self.config.arm == "A" else soft
        elif self.config.arm == "A":
            discrete = distance.round().clamp_min(0) if distance_logits is None else distance_logits.argmax(-1)
            d_fb = discrete + (distance - distance.detach())
        else:
            d_fb = distance if self.config.nonnegative_output else distance.clamp_min(0)
        r_fb = r_prob
        if self.config.arm == "A":
            r_fb = (r_prob >= 0.5).to(r_prob.dtype) + (r_prob - r_prob.detach())
        field_valid = valid.unsqueeze(-1) if self.uses_codebook else valid
        d_fb = torch.where(src, anchor, d_fb).masked_fill(~field_valid, 0.)
        r_fb = torch.where(inputs.source, 1., r_fb).masked_fill(~valid, 0.)
        if self.config.feedback_grad == "detach":
            d_fb, r_fb = d_fb.detach(), r_fb.detach()

        keys = _gather_nodes(self.pred_k(prior), indices[:, :, 1:])
        query = self.pred_q(nodes).unsqueeze(2)
        scores = (query * keys).sum(-1) * (keys.shape[-1] ** -0.5)
        edge_bias = self.pred_edge(embeddings).squeeze(-1)
        scores = scores + edge_bias[edge_types[:, :, 1:]]
        pred_logits = scores.masked_fill(~inputs.edge_mask, torch.finfo(scores.dtype).min)
        pred_prob = pred_logits.softmax(dim=-1).masked_fill(~inputs.edge_mask, 0.)
        return RoundOutput(distance, logits, pred_logits, pred_prob, self_attn.masked_fill(~valid, 0.),
                           (d_fb, r_fb, hidden), distance_logits)

    def step(self, inputs, state):
        return self._step(inputs, state, self._layout(inputs))

    def rollout(self, inputs, steps, state_hook=None):
        """Yield rounds 1..steps. A hook may return a replacement (d,r,h) at a boundary."""
        state = self.initial_state(inputs)
        layout = self._layout(inputs)
        for t in range(1, steps + 1):
            out = self._step(inputs, state, layout)
            yield out
            state = out.state
            if t < steps and state_hook is not None:
                replaced = state_hook(t, *state)
                if replaced is not None:
                    state = replaced

    def forward(self, inputs, steps, state_hook=None):
        return list(self.rollout(inputs, steps, state_hook))


def distance_loss_per_node(output, distance, reachable):
    """Distance loss in training units, with only reachable non-source slots supervised."""
    target_d = distance.masked_fill(~reachable, 0.)
    logits = getattr(output, "distance_logits", None)
    if logits is None:
        return F.smooth_l1_loss(output.distance / DISTANCE_SCALE, target_d / DISTANCE_SCALE,
                                beta=DISTANCE_BETA, reduction="none").masked_fill(~reachable, 0.)
    k = logits.shape[-1]
    if ((target_d != target_d.round()) | (target_d < 0) | (target_d >= k)).any():
        raise ValueError(f"classification requires integer target distances in [0,{k - 1}] on supervised nodes")
    labels = target_d.long().masked_fill(~reachable, -100)
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none",
                           ignore_index=-100).reshape_as(labels)


def round_loss(output, inputs, target):
    distance, reached, parents = target
    eligible = inputs.valid & ~inputs.source
    reachable = eligible & reached
    reach_loss = F.binary_cross_entropy_with_logits(
        output.reach_logit, reached.to(output.reach_logit.dtype), reduction="none")
    distance_loss = distance_loss_per_node(output, distance, reachable)
    mass = (output.pred_prob.float() * parents).sum(dim=-1)
    pred_loss = -(mass + 1e-8).log()
    return ((reach_loss * eligible).sum() / eligible.sum().clamp_min(1)
            + ((distance_loss + pred_loss) * reachable).sum() / reachable.sum().clamp_min(1))
