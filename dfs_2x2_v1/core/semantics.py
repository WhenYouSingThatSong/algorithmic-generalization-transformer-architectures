"""Batched, order-free DFS semantic checks (torch ports of data/dfs_semantics.py, tested for equality).

Intermediate predicates are necessary conditions for a reachable CLRS hint state. The final timestamp
check is necessary and sufficient for (pi, d, f) to come from DFS under SOME root and neighbor order.
Self-loops never affect DFS and are ignored.
"""
from typing import Dict, List

import numpy as np
import torch

from dfs_fields import COLOR_BLACK, COLOR_GRAY, COLOR_WHITE
from dfs_semantics import check_dfs_parents
from dfs_state import FieldState

INTERMEDIATE_PREDICATES: tuple = (
    'white_is_untouched', 'gray_is_unfinished', 'black_is_finished', 'stack_is_chain', 'stack_matches_gray_nodes',
    'ticks_are_distinct', 'time_is_latest_tick', 'control_is_on_stack', 'parent_edges_exist')
FINAL_CHECKS: tuple = ('is_tick_permutation', 'is_discovery_before_finish', 'is_parenthesis_nested',
                       'is_parent_tree_edge', 'is_parent_immediate_enclosure', 'is_edge_condition_met', 'all_black')


def strict_edges(adjacency: torch.Tensor) -> torch.Tensor:
    eye = torch.eye(adjacency.shape[-1], dtype=torch.bool, device=adjacency.device)
    return (adjacency > .5) & ~eye


def gather_rows(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    return values.gather(-1, index.unsqueeze(-1)).squeeze(-1)


def parent_edges_exist(pi: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    rows = torch.arange(pi.shape[0], device=pi.device)[:, None]
    node = torch.arange(pi.shape[-1], device=pi.device).expand_as(pi)
    return ((pi == node) | edges[rows, pi, node]).all(-1)


def walk_stack(s_prev: torch.Tensor, top: torch.Tensor) -> tuple:
    """Marks nodes reached from the stack top along s_prev; a chain must end in a self pointer within n hops."""
    graphs, node_count = s_prev.shape
    rows = torch.arange(graphs, device=s_prev.device)
    on_stack = torch.zeros(graphs, node_count, dtype=torch.bool, device=s_prev.device)
    node = top.clone()
    for _ in range(node_count):
        on_stack[rows, node] = True
        node = s_prev[rows, node]
    return on_stack, s_prev[rows, node] == node


def ticks_distinct(d: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    ticks, _ = torch.cat((d, f), -1).sort(-1)
    duplicate = (ticks[:, 1:] == ticks[:, :-1]) & (ticks[:, 1:] > 0)
    return ~duplicate.any(-1)


def check_intermediate(state: FieldState, adjacency: torch.Tensor) -> Dict[str, torch.Tensor]:
    """state fields are decoded integers (ticks may be float); returns predicate -> [B] bool."""
    pi, s_prev, color, d, f = state.pi_h, state.s_prev, state.color, state.d, state.f
    node = torch.arange(pi.shape[-1], device=pi.device).expand_as(pi)
    white, gray, black = color == COLOR_WHITE, color == COLOR_GRAY, color == COLOR_BLACK
    on_stack, is_chain = walk_stack(s_prev, state.s_last)
    top_is_gray = gather_rows(gray, state.s_last)
    top_mask = (node == state.s_last[:, None]) & ~top_is_gray[:, None]
    stack_below_top = on_stack & ~top_mask
    latest = torch.cat((d, f), -1).max(-1).values
    return dict(
        white_is_untouched=(~white | ((d == 0) & (f == 0) & (pi == node) & (s_prev == node))).all(-1),
        gray_is_unfinished=(~gray | (f == 0)).all(-1),
        black_is_finished=(~black | ((d > 0) & (f > d))).all(-1),
        stack_is_chain=is_chain,
        stack_matches_gray_nodes=is_chain & (stack_below_top == gray).all(-1),
        ticks_are_distinct=ticks_distinct(d, f),
        time_is_latest_tick=state.time == latest,
        control_is_on_stack=(state.u == state.s_last) | (state.u == gather_rows(s_prev, state.s_last)),
        parent_edges_exist=parent_edges_exist(pi, strict_edges(adjacency)))


def all_true(checks: Dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.stack(list(checks.values()), -1).all(-1)


def enclosing_parent(d: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """Immediate enclosing interval (largest enclosing d), or the node itself."""
    encloses = (d[:, :, None] < d[:, None, :]) & (f[:, :, None] > f[:, None, :])  # [b, i, j]: i encloses j
    score = torch.where(encloses, d[:, :, None], torch.full_like(encloses, -1, dtype=d.dtype))
    best_score, best = score.max(1)
    node = torch.arange(d.shape[-1], device=d.device).expand_as(best)
    return torch.where(best_score >= 0, best, node)


def check_final(pi: torch.Tensor, d: torch.Tensor, f: torch.Tensor, color: torch.Tensor,
                adjacency: torch.Tensor) -> Dict[str, torch.Tensor]:
    node_count = pi.shape[-1]
    edges = strict_edges(adjacency)
    ticks, _ = torch.cat((d, f), -1).sort(-1)
    expected = torch.arange(1, 2 * node_count + 1, device=d.device, dtype=ticks.dtype)
    starts_inside = (d[:, :, None] < d[:, None, :]) & (d[:, None, :] < f[:, :, None])
    ends_outside = f[:, None, :] > f[:, :, None]
    edge_ok = ~edges | (d[:, None, :] < f[:, :, None])  # edge u->v requires d[v] < f[u]
    return dict(
        is_tick_permutation=(ticks == expected).all(-1),
        is_discovery_before_finish=(d < f).all(-1),
        is_parenthesis_nested=~(starts_inside & ends_outside).flatten(1).any(-1),
        is_parent_tree_edge=parent_edges_exist(pi, edges),
        is_parent_immediate_enclosure=(enclosing_parent(d, f) == pi).all(-1),
        is_edge_condition_met=edge_ok.flatten(1).all(-1),
        all_black=(color == COLOR_BLACK).all(-1))


def parent_only_legal(pi: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
    """Is pi alone a DFS forest for some order? Python per graph (test evaluation only)."""
    pi_np, adjacency_np = pi.cpu().numpy(), adjacency.cpu().numpy()
    results: List[bool] = [check_dfs_parents(adjacency_np[g], pi_np[g]).is_legal() for g in range(len(pi_np))]
    return torch.tensor(np.array(results, dtype=bool), device=pi.device)
