"""Teacher-anchored K-step free rollout, identical for all four groups.

A batch trajectory of T hints (T-1 transitions) is cut into windows of K
transitions at a random offset. Each window starts from the TEACHER hint
(encoded by the shared StateEncoder) and then runs K steps on the model's own
feedback. Teacher-input ratio is therefore 1/K for every group; only the
feedback representation and (B/D) anchor corruption differ.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from dfs_corruption import CorruptionConfig, CorruptionRecord, corrupt_anchor
from dfs_looped_model import DfsLoopedModel, prepare_graph
from dfs_state import ALL_FIELDS, FieldState, compare_fields, compute_field_losses, decode_fields, slice_teacher


@dataclass(frozen=True)
class WindowPlan:
    starts: torch.Tensor
    ends: torch.Tensor


@dataclass
class RolloutResult:
    loss: torch.Tensor
    field_losses: Dict[str, float]
    field_accuracy: Dict[str, float]
    teacher_inputs: int
    model_steps: int
    corruption: Optional[CorruptionRecord] = None
    recovery_by_step: List[Dict[str, float]] = field(default_factory=list)


def plan_windows(transitions: int, window: int, offset: int) -> WindowPlan:
    """Window m covers transitions [start, end); offset in [0, window) shifts the grid."""
    raw: torch.Tensor = torch.arange(offset - window, transitions, window)
    starts: torch.Tensor = raw.clamp_min(0)
    ends: torch.Tensor = (raw + window).clamp_max(transitions)
    keep: torch.Tensor = ends > starts
    return WindowPlan(starts=starts[keep], ends=ends[keep])


def expand_batch(batch: Dict[str, torch.Tensor], repeats: int) -> Dict[str, torch.Tensor]:
    return {k: v.repeat_interleave(repeats, 0) for k, v in batch.items()}


def summarize_recovery(record: CorruptionRecord, correct: Dict[str, torch.Tensor]) -> Dict[str, float]:
    changed = sum(int(record.changed[k].sum()) for k in record.changed)
    recovered = sum(int((record.changed[k] & correct[k]).sum()) for k in record.changed)
    kept_cells = sum(int((~record.changed[k]).sum()) for k in record.changed)
    kept_correct = sum(int((~record.changed[k] & correct[k]).sum()) for k in record.changed)
    return dict(changed_cells=changed, wrong_to_correct=recovered / changed if changed else float('nan'),
                correct_to_correct=kept_correct / kept_cells if kept_cells else float('nan'))


def build_anchor(model: DfsLoopedModel, batch: Dict[str, torch.Tensor], starts: torch.Tensor,
                 corruption: Optional[CorruptionConfig], generator: torch.Generator) -> Tuple[FieldState, Optional[CorruptionRecord]]:
    anchor: FieldState = slice_teacher(batch, starts)
    if corruption is None or not model.group.has_self_correction:
        return anchor, None
    previous: FieldState = slice_teacher(batch, (starts - 1).clamp_min(0))
    return corrupt_anchor(anchor, previous, starts > 0, corruption, generator)


def run_windows(model: DfsLoopedModel, batch: Dict[str, torch.Tensor], window: int, offset: int,
                corruption: Optional[CorruptionConfig], generator: torch.Generator) -> RolloutResult:
    plan: WindowPlan = plan_windows(batch['pi_h'].shape[1] - 1, window, offset)
    windows: int = len(plan.starts)
    expanded: Dict[str, torch.Tensor] = expand_batch(batch, windows)
    starts: torch.Tensor = plan.starts.repeat(batch['pi_h'].shape[0]).to(batch['pi_h'].device)
    ends: torch.Tensor = plan.ends.repeat(batch['pi_h'].shape[0]).to(batch['pi_h'].device)
    graph: Dict[str, torch.Tensor] = prepare_graph(expanded['A'], expanded['pos'])
    anchor, record = build_anchor(model, expanded, starts, corruption, generator)
    recurrent: torch.Tensor = model.encode_anchor(anchor, graph)
    return unroll(model, expanded, graph, recurrent, starts, ends, window, record)


def unroll(model: DfsLoopedModel, batch: Dict[str, torch.Tensor], graph: Dict[str, torch.Tensor],
           recurrent: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor, window: int,
           record: Optional[CorruptionRecord]) -> RolloutResult:
    total, valid_steps = 0., 0
    loss_sum: Dict[str, float] = {k: 0. for k in ALL_FIELDS}
    hit_sum: Dict[str, float] = {k: 0. for k in ALL_FIELDS}
    recovery: List[Dict[str, float]] = []
    for k in range(1, window + 1):
        is_valid: torch.Tensor = starts + k <= ends
        if not is_valid.any():
            break
        logits, latent = model.step(recurrent, graph)
        target: FieldState = slice_teacher(batch, torch.minimum(starts + k, ends))
        losses: Dict[str, torch.Tensor] = compute_field_losses(logits, target)
        weight: torch.Tensor = is_valid.float()
        total = total + sum((v * weight).sum() for v in losses.values())
        valid_steps += int(is_valid.sum())
        correct: Dict[str, torch.Tensor] = compare_fields(decode_fields(logits), target)
        accumulate_metrics(loss_sum, hit_sum, losses, correct, is_valid)
        if record is not None and record.is_batch_corrupted:
            recovery.append(summarize_recovery(record, {n: c for n, c in correct.items() if n in record.changed}))
        recurrent = model.feed_back(logits, latent, graph)
    return RolloutResult(loss=total / max(valid_steps, 1),
                         field_losses={k: v / max(valid_steps, 1) for k, v in loss_sum.items()},
                         field_accuracy={k: v / max(valid_steps, 1) for k, v in hit_sum.items()},
                         teacher_inputs=len(starts), model_steps=valid_steps, corruption=record,
                         recovery_by_step=recovery)


def accumulate_metrics(loss_sum: Dict[str, float], hit_sum: Dict[str, float], losses: Dict[str, torch.Tensor],
                       correct: Dict[str, torch.Tensor], is_valid: torch.Tensor) -> None:
    for name in ALL_FIELDS:
        loss_sum[name] += float((losses[name].detach() * is_valid).sum())
        cell_accuracy: torch.Tensor = correct[name].float().reshape(len(is_valid), -1).mean(-1)
        hit_sum[name] += float((cell_accuracy * is_valid).sum())
