"""Free-running trajectories (Loop 0 = initial state), exact/semantic metrics and transitions."""
from collections import defaultdict
from typing import Any
import numpy as np
import torch
from core.semantics import distances, node_validity
from models.corruption import empty_plan
from models.looped_bfs import Batch, LoopedBFS, decode
from models.rollout import rollout_loss, rollout_steps


@torch.no_grad()
def trajectory(model: LoopedBFS, b: Batch, loops: int) -> dict[str, torch.Tensor]:
    """Decoded parent/reach and confidences for loops 0..loops; loop 0 is the initial state."""
    state = model.initial(b)
    parents, reaches, parent_conf, reach_prob = [], [], [], []
    for loop in range(loops+1):
        if loop:
            pointer_logits, reach_logits, z = model.step(b, state)
            state = model.feedback(pointer_logits, reach_logits, z)
            parent_conf.append(pointer_logits.softmax(-1).max(-1).values)
            reach_prob.append(reach_logits.sigmoid())
        else:
            parent_conf.append(torch.ones_like(b['s']))
            reach_prob.append(b['s'].clone())
        parent, reach = decode(state)
        parents.append(parent)
        reaches.append(reach)
    return dict(parent=torch.stack(parents), reach=torch.stack(reaches),
                parent_confidence=torch.stack(parent_conf), reach_probability=torch.stack(reach_prob))


def loop_metrics(parent: torch.Tensor, reach: torch.Tensor, b: Batch, dist: torch.Tensor) -> dict[str, int]:
    exact_parent = parent == b['out']
    exact_reach = reach == (b['final_reach'] > .5)
    valid = node_validity(parent, reach, b['adj'], dist)
    return dict(nodes=parent.numel(), graphs=parent.shape[0],
                exact_parent=int(exact_parent.sum()), exact_reach=int(exact_reach.sum()),
                exact_fs=int((exact_parent & exact_reach).all(-1).sum()),
                semantic_joint_node=int(valid.sum()), semantic_fs=int(valid.all(-1).sum()))


def transition_counts(valid_before: torch.Tensor, valid_after: torch.Tensor) -> dict[str, int]:
    return dict(valid_to_valid=int((valid_before & valid_after).sum()), valid_to_invalid=int((valid_before & ~valid_after).sum()),
                invalid_to_valid=int((~valid_before & valid_after).sum()), invalid_to_invalid=int((~valid_before & ~valid_after).sum()))


def ratios(counts: dict[str, int]) -> dict[str, float | None]:
    out: dict[str, Any] = dict(counts)
    div = lambda a, b: counts[a]/counts[b] if counts.get(b) else None
    out.update(exact_parent_acc=div('exact_parent', 'nodes'), exact_reach_acc=div('exact_reach', 'nodes'),
               exact_fs_rate=div('exact_fs', 'graphs'), semantic_node_rate=div('semantic_joint_node', 'nodes'),
               semantic_fs_rate=div('semantic_fs', 'graphs'))
    if 'valid_to_valid' in counts:
        valid_before = counts['valid_to_valid']+counts['valid_to_invalid']
        invalid_before = counts['invalid_to_valid']+counts['invalid_to_invalid']
        out.update(retention=counts['valid_to_valid']/valid_before if valid_before else None,
                   regression=counts['valid_to_invalid']/valid_before if valid_before else None,
                   recovery=counts['invalid_to_valid']/invalid_before if invalid_before else None)
    return out


@torch.no_grad()
def evaluate_trajectories(model: LoopedBFS, batches: list[Batch], loops: int,
                          keep_arrays: bool = False) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    model.eval()
    totals: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    arrays: dict[str, list[np.ndarray]] = defaultdict(list)
    for b in batches:
        dist = distances(b['adj'], b['s'])
        traj = trajectory(model, b, loops)
        previous_valid = None
        for loop in range(loops+1):
            valid = node_validity(traj['parent'][loop], traj['reach'][loop], b['adj'], dist)
            for key, value in loop_metrics(traj['parent'][loop], traj['reach'][loop], b, dist).items():
                totals[loop][key] += value
            if previous_valid is not None:
                for key, value in transition_counts(previous_valid, valid).items():
                    totals[loop][key] += value
            previous_valid = valid
        if keep_arrays:
            arrays['parent'].append(traj['parent'].cpu().numpy().astype(np.int16))
            arrays['reach'].append(traj['reach'].cpu().numpy())
            arrays['parent_confidence'].append(traj['parent_confidence'].cpu().numpy().astype(np.float16))
            arrays['reach_probability'].append(traj['reach_probability'].cpu().numpy().astype(np.float16))
            arrays['distance'].append(dist.cpu().numpy().astype(np.int16))
    curve = [dict(loop=loop, **ratios(dict(totals[loop]))) for loop in range(loops+1)]
    stacked = {k: np.concatenate(v, axis=1 if k != 'distance' else 0) for k, v in arrays.items()}
    return curve, stacked


@torch.no_grad()
def validate(model: LoopedBFS, batches: list[Batch], config: dict[str, Any]) -> dict[str, Any]:
    model.eval()
    loops = max(rollout_steps(b) for b in batches)+1
    loss_sums: dict[str, float] = defaultdict(float)
    graphs = 0
    for b in batches:
        _, record = rollout_loss(model, b, empty_plan(rollout_steps(b), *b['s'].shape), config)
        for key in ('loss', 'pointer_ce', 'reach_bce'):
            loss_sums[key] += record[key]*len(b['s'])
        graphs += len(b['s'])
    curve, _ = evaluate_trajectories(model, batches, loops)
    final = curve[-1]
    return dict(loops=loops, uses_oracle_depth=True, **{k: v/graphs for k, v in loss_sums.items()},
                exact_fs=final['exact_fs_rate'], semantic_fs=final['semantic_fs_rate'],
                semantic_node=final['semantic_node_rate'], exact_parent=final['exact_parent_acc'])
