"""Looped BFS transformer shared by all four groups; only `latent` changes the feedback path.

Submodule names match bfs/clrs_bfs_v2.Model so historical checkpoints load with strict=True.
"""
from typing import Any
import torch
from torch import nn
import torch.nn.functional as F
from Simtransformer.simtransformer.model_base import TransformerEncoder
from Simtransformer.simtransformer.utils import EasyDict

State = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
Batch = dict[str, torch.Tensor]
LATENTS: tuple[str, ...] = ('discrete', 'continuous')


class LoopedBFS(nn.Module):
    def __init__(self, backbone: dict[str, Any], latent: str):
        super().__init__()
        if latent not in LATENTS:
            raise ValueError(f'unknown latent {latent}')
        hidden = int(backbone['hidden_size'])
        self.latent = latent
        self.hidden = hidden
        self.node = nn.Linear(5, hidden)
        self.input = nn.Linear(3*hidden+2, hidden)
        self.enc = TransformerEncoder(EasyDict(dict(backbone)))
        self.q = nn.Linear(hidden, hidden)
        self.k = nn.Linear(hidden, hidden)
        self.edge_bias = nn.Linear(3, 1)
        self.reach_head = nn.Linear(hidden, 1)
        # Present in both latents for an identical parameter inventory; only continuous reads it.
        self.hidden_input = nn.Linear(hidden, hidden, bias=False)

    def initial(self, b: Batch) -> State:
        batch, n = b['s'].shape
        parent = torch.eye(n, device=b['s'].device)[None].expand(batch, -1, -1)
        return parent, b['s'], torch.zeros(batch, n, self.hidden, device=b['s'].device)

    def step(self, b: Batch, state: State, static_off: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        parent, reach, hidden = state
        adj, source, pos = b['adj'], b['s'], b['pos']
        n = source.shape[-1]
        eye = torch.eye(n, device=source.device)[None].expand(source.shape[0], -1, -1)
        degree = adj.sum(-1).clamp_min(1)
        degree_feature, source_in, graph_adj = degree/n, source, adj
        if static_off:
            # Intervention only: hide the original graph input; pos, eye, parent and reach remain.
            degree_feature, source_in, graph_adj = torch.zeros_like(degree), torch.zeros_like(source), torch.zeros_like(adj)
        base = self.node(torch.stack((source_in, pos, reach, degree_feature, parent.diagonal(dim1=-2, dim2=-1)), -1))
        neighbors = graph_adj @ base / degree[..., None]
        inp = self.input(torch.cat((base, neighbors, parent @ base, reach[..., None], source_in[..., None]), -1))
        if self.latent == 'continuous':
            inp = inp + self.hidden_input(hidden)
        z = self.enc(inp)
        pointer_logits = self.q(z) @ self.k(z).transpose(-1, -2) / self.hidden**.5
        pointer_logits = pointer_logits + self.edge_bias(torch.stack((graph_adj, eye, parent), -1)).squeeze(-1)
        reach_logits = self.reach_head(z).squeeze(-1)
        return pointer_logits, reach_logits, z

    def feedback(self, pointer_logits: torch.Tensor, reach_logits: torch.Tensor, z: torch.Tensor) -> State:
        parent_soft, reach_soft = pointer_logits.softmax(-1), reach_logits.sigmoid()
        if self.latent == 'continuous':
            return parent_soft, reach_soft, z
        parent_hard = F.one_hot(pointer_logits.argmax(-1), pointer_logits.shape[-1]).to(parent_soft.dtype)
        reach_hard = (reach_logits > 0).to(reach_soft.dtype)
        # Forward value is exactly hard (x - x.detach() == 0); backward is straight-through.
        return (parent_hard + (parent_soft - parent_soft.detach()),
                reach_hard + (reach_soft - reach_soft.detach()),
                torch.zeros_like(z))


def decode(state: State) -> tuple[torch.Tensor, torch.Tensor]:
    return state[0].argmax(-1), state[1] > .5


def build_model(config: dict[str, Any]) -> LoopedBFS:
    return LoopedBFS(config['backbone'], config['latent'])
