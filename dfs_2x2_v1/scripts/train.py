"""Train one (capacity, group, seed) under the locked DFS 2x2 contract (free running, full BPTT)."""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core  # noqa: E402,F401  (puts the read-only DFS modules on sys.path)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from core.contract import CAPACITIES, GROUPS, build_config  # noqa: E402
from core.corruption import CorruptionSchedule, draw_batch_plan, plan_generator  # noqa: E402
from core.data import load_fixed, sequential_batches, take  # noqa: E402
from core.evaluation import validate  # noqa: E402
from core.losses import TICK_LOSS_MODES  # noqa: E402
from core.model import build_model  # noqa: E402
from core.rollout import rollout_loss, rollout_steps  # noqa: E402
from core.runtime import STAGES, check_output_dir, resolve_device, source_hashes  # noqa: E402

SUM_KEYS: tuple = ('masked_cells', 'error_vs_teacher', 'changed_vs_model', 'decoded_equals_target', 'unmasked_changed',
                   'recovery_loss_sum', 'one_step_recovered', 'corrupted_batch', 'error_vs_teacher_parent',
                   'error_vs_teacher_stack', 'error_vs_teacher_visit', 'error_vs_teacher_timestamp', 'error_vs_teacher_control')
FIELD_LOSS_KEYS: tuple = ('loss_pi_h', 'loss_s_prev', 'loss_color', 'loss_d', 'loss_f', 'loss_s', 'loss_u', 'loss_v',
                          'loss_s_last', 'loss_time')
VALIDATION_BATCH: int = 32
STOPPING_KEYS: tuple = ('epochs', 'max_updates')


def run_config(a: argparse.Namespace) -> Dict[str, Any]:
    config = build_config(a.capacity, a.group)
    limits = dict(train_limit=a.train_limit, val_limit=a.val_limit, epochs=a.epochs, max_updates=a.max_updates,
                  force_corruption=a.force_corruption, gradient_clip=a.gradient_clip, tick_loss=a.tick_loss,
                  bptt_window=a.bptt_window)
    if a.stage != 'smoke' and a.force_corruption:
        raise PermissionError('--force-corruption is a smoke-only diagnostic')
    if a.stage == 'formal' and any(v not in (None, False) for v in limits.values()):
        raise PermissionError('formal runs may not override the contract')
    if a.gradient_clip is not None:
        config['optimization']['gradient_clip'] = a.gradient_clip
    if a.tick_loss is not None:
        config['loss'].update(ticks=a.tick_loss, time=a.tick_loss)
    if a.bptt_window is not None:
        config['rollout']['bptt_window'] = a.bptt_window
    config['run'] = dict(stage=a.stage, seed=a.seed, device=a.device, memory_fraction=a.memory_fraction,
                         source_sha256=source_hashes(), **limits)
    return config


def epoch_summary(sums: Dict[str, float], graphs: int, clean: List[float], dirty: List[float]) -> Dict[str, Any]:
    masked = sums.get('masked_cells', 0)
    per_cell = lambda k: sums.get(k, 0) / masked if masked else None
    out = dict(train_loss=sums['loss'] / graphs, base_loss_clean_batches=float(np.mean(clean)) if clean else None,
               loss_corrupted_batches=float(np.mean(dirty)) if dirty else None,
               corrupted_batches=int(sums.get('corrupted_batch', 0)), masked_cells=int(masked),
               error_rate_vs_teacher=per_cell('error_vs_teacher'), changed_rate_vs_model=per_cell('changed_vs_model'),
               decoded_equals_target_rate=per_cell('decoded_equals_target'), unmasked_changed=int(sums.get('unmasked_changed', 0)),
               recovery_loss=per_cell('recovery_loss_sum'), one_step_recovery_rate=per_cell('one_step_recovered'))
    out.update({f'train_{k}': sums[k] / graphs for k in FIELD_LOSS_KEYS})
    out.update({k: int(sums.get(k, 0)) for k in SUM_KEYS if k.startswith('error_vs_teacher_')})
    return out


def l2_norm(tensors: List[torch.Tensor]) -> float:
    if not tensors:
        return 0.
    return float(torch.sqrt(sum(t.detach().float().pow(2).sum() for t in tensors)))


def gradient_norm(model: torch.nn.Module) -> float:
    return l2_norm([p.grad for p in model.parameters() if p.grad is not None])


def parameter_norm(model: torch.nn.Module) -> float:
    return l2_norm([p.data for p in model.parameters()])


def gpu_peaks(device: torch.device) -> Dict[str, Optional[int]]:
    if device.type != 'cuda':
        return dict(gpu_max_memory_allocated=None, gpu_max_memory_reserved=None)
    return dict(gpu_max_memory_allocated=torch.cuda.max_memory_allocated(device),
                gpu_max_memory_reserved=torch.cuda.max_memory_reserved(device))


def save_atomic(payload: Dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def save_last(out: Path, model, optimizer, config: Dict[str, Any], progress: Dict[str, Any], shuffle, plans) -> None:
    payload = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), config=config, **progress,
                   torch_rng=torch.get_rng_state(), shuffle_rng=shuffle.get_state(), plan_rng=plans.get_state(),
                   cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
    save_atomic(payload, out / 'last.pt')


def is_better(validation: Dict[str, Any], best: Optional[Dict[str, Any]]) -> bool:
    if best is None:
        return True
    return (validation['semantic_fs'], -validation['loss']) > (best['semantic_fs'], -best['loss'])


def run_identity(config: Dict[str, Any]) -> Dict[str, Any]:
    """Config without stopping limits: extending epochs/max_updates continues the same run."""
    identity = json.loads(json.dumps(config))
    for key in STOPPING_KEYS:
        identity['run'].pop(key, None)
    return identity


def restore(out: Path, device: torch.device, config: Dict[str, Any], model, optimizer, shuffle, plans) -> Dict[str, Any]:
    saved = torch.load(out / 'last.pt', map_location=device, weights_only=False)
    if run_identity(saved['config']) != run_identity(config):
        raise RuntimeError('resume configuration changed')
    model.load_state_dict(saved['model'])
    optimizer.load_state_dict(saved['optimizer'])
    torch.set_rng_state(saved['torch_rng'].cpu())
    shuffle.set_state(saved['shuffle_rng'].cpu())
    plans.set_state(saved['plan_rng'].cpu())
    if device.type == 'cuda':
        torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']])
    return {k: saved[k] for k in ('epoch', 'global_step', 'seconds', 'best_validation')}


def train_epoch(model, optimizer, train, order: torch.Tensor, train_count: int, batch_size: int, device, plans, schedule,
                config: Dict[str, Any], progress: Dict[str, Any], write, a: argparse.Namespace, epoch: int) -> Dict[str, Any]:
    model.train()
    sums: Dict[str, float] = defaultdict(float)
    clean, dirty, grad_norms = [], [], []
    graphs = 0
    for i in range(0, train_count, batch_size):
        batch = take(train, order[i:i + batch_size], device)
        plan = draw_batch_plan(plans, rollout_steps(batch), *batch['pos'].shape, schedule, force_apply=a.force_corruption)
        optimizer.zero_grad()
        loss, record = rollout_loss(model, batch, plan, config)
        if not torch.isfinite(loss):
            raise RuntimeError('nonfinite loss')
        loss.backward()
        grad_norm = gradient_norm(model)
        if not np.isfinite(grad_norm):
            raise RuntimeError('nonfinite gradient')
        grad_norms.append(grad_norm)
        clip = config['optimization']['gradient_clip']
        if clip != 'none':
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip))
        optimizer.step()
        progress['global_step'] += 1
        size = len(batch['pos'])
        graphs += size
        for key in ('loss',) + FIELD_LOSS_KEYS:
            sums[key] += record[key] * size
        for key in SUM_KEYS:
            sums[key] += record.get(key, 0)
        (dirty if record['corrupted_batch'] else clean).append(record['loss'])
        write(dict(event='step', epoch=epoch + 1, global_step=progress['global_step'], grad_norm=grad_norm,
                   **{k: record.get(k) for k in ('loss', 'masked_cells', 'error_vs_teacher', 'one_step_recovered')}))
        if a.max_updates is not None and progress['global_step'] >= a.max_updates:
            break
    return dict(grad_norm_mean=float(np.mean(grad_norms)) if grad_norms else None,
                grad_norm_max=max(grad_norms) if grad_norms else None, **epoch_summary(sums, graphs, clean, dirty))


def main(a: argparse.Namespace) -> None:
    out = Path(a.out)
    check_output_dir(out, a.stage)
    device = resolve_device(a.device, a.stage)
    torch.set_num_threads(a.threads)
    torch.set_float32_matmul_precision('medium')
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(a.memory_fraction)
    config = run_config(a)
    out.mkdir(parents=True, exist_ok=True)
    train = load_fixed(config['data']['train'])
    validation = sequential_batches(load_fixed(config['data']['validation']), device, VALIDATION_BATCH, a.val_limit)
    train_count = len(train['A']) if a.train_limit is None else a.train_limit
    batch_size = int(config['optimization']['batch_size'])
    epochs = int(config['optimization']['epochs']) if a.epochs is None else a.epochs
    model = build_model(config).to(device)
    o = config['optimization']
    optimizer = torch.optim.AdamW(model.parameters(), lr=o['lr'], betas=tuple(o['betas']), eps=o['eps'], weight_decay=o['weight_decay'])
    schedule = CorruptionSchedule.from_config(config)
    shuffle = torch.Generator().manual_seed(a.seed)
    plans = plan_generator(a.seed, schedule)
    progress: Dict[str, Any] = dict(epoch=0, global_step=0, seconds=0., best_validation=None)
    if (out / 'last.pt').exists():
        progress = restore(out, device, config, model, optimizer, shuffle, plans)
    elif (out / 'config.json').exists() and run_identity(json.loads((out / 'config.json').read_text())) != run_identity(config):
        raise RuntimeError('refusing to overwrite a different run')
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    log = (out / 'metrics.jsonl').open('a')
    write = lambda record: (log.write(json.dumps(record) + '\n'), log.flush())
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    start = time.time()
    for epoch in range(progress['epoch'], epochs):
        order = torch.randperm(len(train['A']), generator=shuffle)[:train_count]
        summary = train_epoch(model, optimizer, train, order, train_count, batch_size, device, plans, schedule,
                              config, progress, write, a, epoch)
        result = validate(model, validation, config)
        progress.update(epoch=epoch + 1, seconds=progress['seconds'] + time.time() - start)
        start = time.time()
        if is_better(result, progress['best_validation']):
            progress['best_validation'] = dict(result, epoch=epoch + 1)
            save_atomic(dict(model=model.state_dict(), config=config, epoch=epoch + 1, validation=result), out / 'best.pt')
        write(dict(event='epoch_complete', epoch=epoch + 1, global_step=progress['global_step'], seconds=progress['seconds'],
                   parameter_norm=parameter_norm(model), **gpu_peaks(device), **summary, validation=result))
        save_last(out, model, optimizer, config, progress, shuffle, plans)
        if a.max_updates is not None and progress['global_step'] >= a.max_updates:
            break
    log.close()
    (out / 'DONE').write_text(f'{progress["epoch"]} epochs, {progress["global_step"]} updates\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--capacity', choices=CAPACITIES, required=True)
    p.add_argument('--group', choices=GROUPS, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--stage', choices=STAGES, default='smoke')
    p.add_argument('--device', default='cpu')
    p.add_argument('--memory-fraction', type=float, default=.45)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--train-limit', type=int)
    p.add_argument('--val-limit', type=int)
    p.add_argument('--epochs', type=int)
    p.add_argument('--max-updates', type=int)
    p.add_argument('--force-corruption', action='store_true')
    p.add_argument('--gradient-clip', type=float)
    p.add_argument('--tick-loss', choices=TICK_LOSS_MODES)
    p.add_argument('--bptt-window', type=int)
    main(p.parse_args())
