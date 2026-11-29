"""BFS semantic verifier (torch port of reports/bfs_phase5/evaluate_phase5.py distances/validity)."""
import torch


def distances(adj: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    """Directed queue-BFS distances, adj[u, v] means u -> v; unreachable nodes get -1."""
    graphs, n = source.shape
    edges = adj > .5
    frontier = torch.zeros(graphs, n, dtype=torch.bool, device=adj.device)
    frontier[torch.arange(graphs), source.argmax(-1)] = True
    result = torch.where(frontier, 0, -1).long()
    for depth in range(1, n):
        reached = (frontier.unsqueeze(-1) & edges).any(1) & (result < 0)
        if not reached.any():
            break
        result[reached] = depth
        frontier = reached
    return result


def parent_validity(parent: torch.Tensor, adj: torch.Tensor, dist: torch.Tensor) -> torch.Tensor:
    """Legal shortest-path parent for reachable non-source nodes; self pointer otherwise."""
    graphs, n = parent.shape
    graph_index = torch.arange(graphs, device=parent.device)[:, None]
    node_index = torch.arange(n, device=parent.device)[None, :]
    in_bounds = (parent >= 0) & (parent < n)
    safe = parent.clamp(0, n-1)
    has_edge = adj[graph_index, safe, node_index] > .5
    parent_dist = dist[graph_index, safe]
    local = in_bounds & has_edge & (parent_dist >= 0) & (parent_dist+1 == dist)
    return torch.where(dist > 0, local, in_bounds & (parent == node_index))


def node_validity(parent: torch.Tensor, reach: torch.Tensor, adj: torch.Tensor, dist: torch.Tensor) -> torch.Tensor:
    return parent_validity(parent, adj, dist) & (reach == (dist >= 0))
