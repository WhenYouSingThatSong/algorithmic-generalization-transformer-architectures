"""Train one (capacity, group, seed) under the locked 2x2 contract."""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXPERIMENT_ROOT), str(EXPERIMENT_ROOT.parent)]
import numpy as np
import torch
from core.contract import CAPACITIES, GROUPS, build_config
from core.data import load_fixed, sequential_batches, take
from core.evaluation import validate
from core.runtime import STAGES, check_output_dir, resolve_device, source_hashes
from models.corruption import CorruptionSchedule, draw_batch_plan, plan_generator
from models.looped_bfs import build_model
from models.rollout import rollout_loss, rollout_steps

SUM_KEYS: tuple[str, ...] = ('masked_nodes', 'parent_error_vs_teacher', 'reach_error_vs_teacher', 'any_error_vs_teacher',
                             'parent_changed_vs_model', 'reach_changed_vs_model', 'decoded_equals_target', 'unmasked_changed',
                             'recovery_pointer_ce_sum', 'recovery_reach_bce_sum', 'one_step_recovered', 'corrupted_batch')


def run_config(a: argparse.Namespace) -> dict:
    config = build_config(a.capacity, a.group)
    limits = dict(train_limit=a.train_limit, val_limit=a.val_limit, epochs=a.epochs, max_updates=a.max_updates)
    if a.stage == 'formal' and any(v is not None for v in limits.values()):
        raise PermissionError('formal runs may not override the contract')
    config['run'] = dict(stage=a.stage, seed=a.seed, device=a.device, memory_fraction=a.memory_fraction,
                         source_sha256=source_hashes(), **limits)
    return config


def epoch_summary(sums: dict[str, float], graphs: int, clean: list[float], dirty: list[float]) -> dict:
    masked = sums.get('masked_nodes', 0)
    per_node = lambda k: sums[k]/masked if masked else None
    return dict(train_loss=sums['loss']/graphs, train_pointer_ce=sums['pointer_ce']/graphs, train_reach_bce=sums['reach_bce']/graphs,
                base_loss_clean_batches=float(np.mean(clean)) if clean else None,
                loss_corrupted_batches=float(np.mean(dirty)) if dirty else None,
                corrupted_batches=int(sums.get('corrupted_batch', 0)), masked_nodes=int(masked),
                parent_error_rate_vs_teacher=per_node('parent_error_vs_teacher'), reach_error_rate_vs_teacher=per_node('reach_error_vs_teacher'),
                any_error_rate_vs_teacher=per_node('any_error_vs_teacher'),
                parent_changed_rate_vs_model=per_node('parent_changed_vs_model'), reach_changed_rate_vs_model=per_node('reach_changed_vs_model'),
                decoded_equals_target_rate=per_node('decoded_equals_target'), unmasked_changed=int(sums.get('unmasked_changed', 0)),
                recovery_pointer_ce=per_node('recovery_pointer_ce_sum'), recovery_reach_bce=per_node('recovery_reach_bce_sum'),
                one_step_recovery_rate=per_node('one_step_recovered'))


def l2_norm(tensors: list[torch.Tensor]) -> float:
    """Read-only L2 norm. Does not write into the supplied tensors."""
    if not tensors:
        return 0.
    total = tensors[0].detach().float().pow(2).sum()
    for tensor in tensors[1:]:
        total = total + tensor.detach().float().pow(2).sum()
    return float(torch.sqrt(total))


def gradient_norm(model: torch.nn.Module) -> float:
    return l2_norm([parameter.grad for parameter in model.parameters() if parameter.grad is not None])


def parameter_norm(model: torch.nn.Module) -> float:
    return l2_norm([parameter.data for parameter in model.parameters()])


def gpu_peaks(device: torch.device) -> dict[str, int | None]:
    if device.type != 'cuda':
        return dict(gpu_max_memory_allocated=None, gpu_max_memory_reserved=None)
    return dict(gpu_max_memory_allocated=torch.cuda.max_memory_allocated(device),
                gpu_max_memory_reserved=torch.cuda.max_memory_reserved(device))


def save_checkpoint(out: Path, model, optimizer, config: dict, progress: dict, shuffle, plans) -> None:
    payload = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), config=config, **progress,
                   torch_rng=torch.get_rng_state(), shuffle_rng=shuffle.get_state(), plan_rng=plans.get_state(),
                   cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
    torch.save(payload, out/'last.tmp')
    (out/'last.tmp').replace(out/'last.pt')


def main(a: argparse.Namespace) -> None:
    out = Path(a.out)
    check_output_dir(out, a.stage)
    device = resolve_device(a.device, a.stage)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('medium')
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(a.memory_fraction)
    config = run_config(a)
    out.mkdir(parents=True, exist_ok=True)
    train = load_fixed(config['data']['train'])
    validation = sequential_batches(load_fixed(config['data']['validation']), device, 32, a.val_limit)
    train_count = len(train['s']) if a.train_limit is None else a.train_limit
    batch_size = int(config['optimization']['batch_size'])
    epochs = int(config['optimization']['epochs']) if a.epochs is None else a.epochs
    model = build_model(config).to(device)
    o = config['optimization']
    optimizer = torch.optim.AdamW(model.parameters(), lr=o['lr'], betas=tuple(o['betas']), eps=o['eps'], weight_decay=o['weight_decay'])
    schedule = CorruptionSchedule.from_config(config)
    shuffle = torch.Generator().manual_seed(a.seed)
    plans = plan_generator(a.seed, schedule)
    progress = dict(epoch=0, global_step=0, seconds=0.)
    if (out/'last.pt').exists():
        saved = torch.load(out/'last.pt', map_location=device, weights_only=False)
        if saved['config'] != config:
            raise RuntimeError('resume configuration changed')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        progress = {k: saved[k] for k in progress}
        torch.set_rng_state(saved['torch_rng'].cpu())
        shuffle.set_state(saved['shuffle_rng'].cpu())
        plans.set_state(saved['plan_rng'].cpu())
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']])
    elif (out/'config.json').exists() and json.loads((out/'config.json').read_text()) != json.loads(json.dumps(config)):
        raise RuntimeError('refusing to overwrite a different run')
    (out/'config.json').write_text(json.dumps(config, indent=2))
    log = (out/'metrics.jsonl').open('a')
    write = lambda record: (log.write(json.dumps(record)+'\n'), log.flush())
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    start = time.time()
    for epoch in range(progress['epoch'], epochs):
        order = torch.randperm(len(train['s']), generator=shuffle)[:train_count]
        model.train()
        sums: dict[str, float] = defaultdict(float)
        clean, dirty, graphs = [], [], 0
        step_grad_norms: list[float] = []
        for i in range(0, train_count, batch_size):
            b = take(train, order[i:i+batch_size], device)
            plan = draw_batch_plan(plans, rollout_steps(b), *b['s'].shape, schedule)
            optimizer.zero_grad()
            loss, record = rollout_loss(model, b, plan, config)
            if not torch.isfinite(loss):
                raise RuntimeError('nonfinite loss')
            loss.backward()
            grad_norm = gradient_norm(model)
            if not np.isfinite(grad_norm):
                raise RuntimeError('nonfinite gradient')
            step_grad_norms.append(grad_norm)
            optimizer.step()
            progress['global_step'] += 1
            size = len(b['s'])
            graphs += size
            for key in ('loss', 'pointer_ce', 'reach_bce'):
                sums[key] += record[key]*size
            for key in SUM_KEYS:
                sums[key] += record.get(key, 0)
            (dirty if record['corrupted_batch'] else clean).append(record['loss'])
            write(dict(event='step', epoch=epoch+1, global_step=progress['global_step'], grad_norm=grad_norm,
                       **{k: record.get(k) for k in ('loss', 'pointer_ce', 'reach_bce', 'masked_nodes')}))
            if a.max_updates is not None and progress['global_step'] >= a.max_updates:
                break
        progress.update(epoch=epoch+1, seconds=progress['seconds']+time.time()-start)
        start = time.time()
        write(dict(event='epoch_complete', epoch=epoch+1, global_step=progress['global_step'], seconds=progress['seconds'],
                   gradient_norm_mean=float(np.mean(step_grad_norms)) if step_grad_norms else None,
                   gradient_norm_max=max(step_grad_norms) if step_grad_norms else None,
                   parameter_norm=parameter_norm(model), **gpu_peaks(device),
                   **epoch_summary(sums, graphs, clean, dirty), validation=validate(model, validation, config)))
        save_checkpoint(out, model, optimizer, config, progress, shuffle, plans)
        if a.max_updates is not None and progress['global_step'] >= a.max_updates:
            break
    (out/'DONE').write_text(f'{progress["epoch"]} epochs, {progress["global_step"]} updates\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--capacity', choices=CAPACITIES, required=True)
    p.add_argument('--group', choices=GROUPS, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--stage', choices=STAGES, default='smoke')
    p.add_argument('--device', default='cpu')
    p.add_argument('--memory-fraction', type=float, default=.22)
    p.add_argument('--train-limit', type=int)
    p.add_argument('--val-limit', type=int)
    p.add_argument('--epochs', type=int)
    p.add_argument('--max-updates', type=int)
    main(p.parse_args())
