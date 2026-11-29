"""Free rollout from the input-independent initial hint; exact per-step metrics.

No teacher state is used after hint 0, and hint 0 is a function of n only.
The budget is 3n-1 transitions, fixed by n (not by per-sample oracle length).
"""
from dataclasses import dataclass
from typing import Dict, List

import torch

from dfs_looped_model import DfsLoopedModel, prepare_graph
from dfs_state import ALL_FIELDS, CORE_FIELDS, FieldState, compare_fields, decode_fields, slice_teacher


@dataclass
class RolloutCounts:
    graphs: int
    field_cell_accuracy_by_step: List[Dict[str, float]]
    core_trace_exact: int
    final_core_exact: int
    final_pi_exact: int
    final_decoded: FieldState


def is_core_exact(correct: Dict[str, torch.Tensor]) -> torch.Tensor:
    per_field = [correct[k].reshape(correct[k].shape[0], -1).all(-1) for k in CORE_FIELDS]
    return torch.stack(per_field, -1).all(-1)


def summarize_step(correct: Dict[str, torch.Tensor]) -> Dict[str, float]:
    return {k: float(correct[k].float().mean()) for k in ALL_FIELDS}


@torch.no_grad()
def run_free_rollout(model: DfsLoopedModel, batch: Dict[str, torch.Tensor], extra_steps: int = 0) -> RolloutCounts:
    model.eval()
    graphs, hints = batch['pi_h'].shape[:2]
    graph = prepare_graph(batch['A'], batch['pos'])
    recurrent = model.encode_anchor(slice_teacher(batch, torch.zeros(graphs, dtype=torch.long)), graph)
    trace_exact = torch.ones(graphs, dtype=torch.bool)
    curve: List[Dict[str, float]] = []
    for step in range(1, hints + extra_steps):
        logits, latent = model.step(recurrent, graph)
        decoded = decode_fields(logits)
        correct = compare_fields(decoded, slice_teacher(batch, torch.full((graphs,), min(step, hints - 1))))
        trace_exact &= is_core_exact(correct) | (step >= hints)
        curve.append(summarize_step(correct))
        recurrent = model.feed_back(logits, latent, graph)
    final_correct = compare_fields(decoded, slice_teacher(batch, torch.full((graphs,), hints - 1)))
    return RolloutCounts(graphs=graphs, field_cell_accuracy_by_step=curve,
                         core_trace_exact=int(trace_exact.sum()), final_core_exact=int(is_core_exact(final_correct).sum()),
                         final_pi_exact=int(final_correct['pi_h'].all(-1).sum()), final_decoded=decoded)
