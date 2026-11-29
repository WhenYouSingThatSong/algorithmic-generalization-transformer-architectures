"""Machine-readable configuration audit: pairwise differences and measured effective behaviour per group."""
import itertools
import json
import os
import sys
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES'] = ''
EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXPERIMENT_ROOT), str(EXPERIMENT_ROOT.parent)]
import torch
from core.contract import CAPACITIES, GROUPS, build_config, config_difference
from core.data import load_fixed, take
from core.runtime import source_hashes
from models.corruption import BatchPlan, CorruptionSchedule, draw_batch_plan, plan_generator
from models.looped_bfs import build_model
from models.rollout import rollout_loss, rollout_steps


def effective_behaviour(capacity: str, group: str, b: dict, plan: BatchPlan) -> dict:
    config = build_config(capacity, group)
    torch.manual_seed(0)
    model = build_model(config).eval()
    pl, rl, z = model.step(b, model.initial(b))
    parent, reach, hidden = model.feedback(pl, rl, z)
    model.zero_grad()
    _, record = rollout_loss(model, b, plan, config)
    loss, _ = rollout_loss(model, b, plan, config)
    loss.backward()
    return dict(parent_feedback_exact_one_hot=bool(((parent == 0) | (parent == 1)).all()),
                hidden_fed_back=bool(hidden.abs().sum() > 0), hidden_input_receives_gradient=model.hidden_input.weight.grad is not None,
                corruption_applied_on_forced_batch=record.get('masked_nodes', 0) > 0, rollout_mode=config['rollout']['mode'],
                parameters=sum(p.numel() for p in model.parameters()))


def main() -> None:
    base = build_config('4L384', 'A')
    data = load_fixed(base['data']['train'])
    b = take(data, torch.arange(32), torch.device('cpu'))
    schedule = CorruptionSchedule.from_config(base)
    drawn = draw_batch_plan(plan_generator(42, schedule), rollout_steps(b), 32, 32, schedule)
    plan = BatchPlan(True, drawn.token, drawn.pointer_target, drawn.reach_target)
    audit: dict = dict(shared_contract_sha256=base['shared_contract_sha256'], source_sha256=source_hashes(), capacities={})
    for capacity in CAPACITIES:
        configs = {g: build_config(capacity, g) for g in GROUPS}
        audit['capacities'][capacity] = dict(
            backbone=configs['A']['backbone'], backbone_sha256=configs['A']['backbone_sha256'],
            pairwise_differences={f'{x}-{y}': {k: list(v) for k, v in config_difference(configs[x], configs[y]).items()}
                                  for x, y in itertools.combinations(GROUPS, 2)},
            effective={g: effective_behaviour(capacity, g, b, plan) for g in GROUPS})
    audit['capacity_difference_group_A'] = {k: list(v) for k, v in config_difference(build_config('4L384', 'A'), build_config('2L256', 'A')).items()}
    out = EXPERIMENT_ROOT/'reports'/'config_audit.json'
    out.write_text(json.dumps(audit, indent=2))
    print(json.dumps({c: v['effective'] for c, v in audit['capacities'].items()}, indent=1))


if __name__ == '__main__':
    main()
