"""Positive integer single-source shortest paths on an undirected weighted grid."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .common import Graph, Instance, ratio


@dataclass(frozen=True)
class WeightedPath:
    edge_max: int = 3
    max_distance: int = 63
    kind = "path"

    @property
    def vocab(self):
        return self.max_distance + 2  # 0..max_distance and infinity

    @property
    def infinity(self):
        return self.max_distance + 1

    def distance_bound(self, size):
        return 2 * (size - 1) * self.edge_max

    def validate(self, size):
        if size < 2 or self.edge_max < 1 or self.max_distance < self.distance_bound(size):
            raise ValueError("Need side >= 2, positive weights and max_distance >= 2*(side-1)*edge_max.")

    def sample(self, size, rounds, batch_size, rng):
        self.validate(size)
        device = rng.device
        nodes = torch.arange(size * size, device=device).view(size, size)
        neighbors = torch.stack([nodes.roll(1, 0), nodes.roll(-1, 0),
                                 nodes.roll(1, 1), nodes.roll(-1, 1)], dim=-1)
        weights = torch.zeros((batch_size, size, size, 4), dtype=torch.long, device=device)
        vertical = torch.randint(1, self.edge_max + 1, (batch_size, size - 1, size), generator=rng, device=device)
        horizontal = torch.randint(1, self.edge_max + 1, (batch_size, size, size - 1), generator=rng, device=device)
        weights[:, 1:, :, 0] = weights[:, :-1, :, 1] = vertical
        weights[:, :, 1:, 2] = weights[:, :, :-1, 3] = horizontal
        source = torch.randint(size * size, (batch_size, 1), generator=rng, device=device)
        fixed = nodes.reshape(1, -1) == source
        initial = torch.where(fixed, 0, self.infinity)
        graph = Graph(neighbors.reshape(1, -1, 4).expand(batch_size, -1, -1),
                      weights.flatten(1, 2), initial, fixed, torch.zeros_like(initial, dtype=torch.float))
        solution, trace = self.oracle(graph, rounds)
        return Instance(graph, solution, trace)

    def relax(self, graph, dist):
        candidates = graph.gather(dist) + graph.weights
        best = candidates.masked_fill(graph.weights == 0, self.infinity).amin(-1)
        return torch.minimum(dist, best)

    def oracle(self, graph, rounds):
        # Positive weights imply a simple optimal path of at most N-1 edges.
        dist = graph.initial
        history = []
        for _ in range(dist.size(1) - 1):
            update = self.relax(graph, dist)
            if len(history) < rounds:
                history.append(update)
            if torch.equal(update, dist):
                break
            dist = update
        history.extend([dist] * (rounds - len(history)))
        return dist, torch.stack(history)

    def loss(self, logits, instance):
        free = (~instance.graph.fixed).expand_as(instance.trace)
        return F.cross_entropy(logits[free], instance.trace[free])

    def donor_ok(self, instance, t, ids, rows, slots, options):
        truth = instance.trace[t - 1, rows, slots, None]
        return (ids[rows, slots, None] == truth) & (options != truth)

    def round_counts(self, instance, t, ids, prev):
        graph = instance.graph
        previous_truth = graph.initial if t == 0 else instance.trace[t - 1]
        truth = instance.trace[t]
        free = ~graph.fixed
        finite = free & (truth != self.infinity)
        infinite = free & (truth == self.infinity)
        changed = (truth != previous_truth) & free
        previous_ok = prev == previous_truth
        usable = previous_ok & (graph.gather(previous_ok) | (graph.weights == 0)).all(-1)
        ready = changed & usable
        correct = ids == truth
        threatened = free & (self.relax(graph, prev) != truth)
        return dict(nodes=free.sum().item(), correct=(correct & free).sum().item(),
                    finite_nodes=finite.sum().item(), finite_correct=(correct & finite).sum().item(),
                    infinity_nodes=infinite.sum().item(), infinity_correct=(correct & infinite).sum().item(),
                    final_distance_correct=(ids.eq(instance.solution) & free).sum().item(),
                    oracle_at_final_distance=(truth.eq(instance.solution) & free).sum().item(),
                    updates=changed.sum().item(), updates_correct=(changed & correct).sum().item(),
                    ready_updates=ready.sum().item(), ready_updates_correct=(ready & correct).sum().item(),
                    threatened=threatened.sum().item(), threatened_correct=(threatened & correct).sum().item(),
                    previously_wrong=(free & ~previous_ok).sum().item(),
                    previously_wrong_now_correct=(free & ~previous_ok & correct).sum().item())

    def scores(self, c):
        return dict(step_accuracy=ratio(c["correct"], c["nodes"]),
                    finite_step_accuracy=ratio(c["finite_correct"], c["finite_nodes"]),
                    infinity_step_accuracy=ratio(c["infinity_correct"], c["infinity_nodes"]),
                    final_distance_accuracy=ratio(c["final_distance_correct"], c["nodes"]),
                    oracle_final_distance_fraction=ratio(c["oracle_at_final_distance"], c["nodes"]),
                    update_accuracy=ratio(c["updates_correct"], c["updates"]),
                    update_accuracy_given_correct_inputs=ratio(c["ready_updates_correct"], c["ready_updates"]),
                    correct_given_threatened=ratio(c["threatened_correct"], c["threatened"]))
