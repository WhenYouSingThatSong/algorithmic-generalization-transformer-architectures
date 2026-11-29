"""Summarize formal training logs, including the 2L256 C seed 42 gradient spike."""
import json
from pathlib import Path
EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]
RUNS = EXPERIMENT_ROOT / 'runs'


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float('nan')
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return ordered[index]


def main() -> None:
    rows = []
    spikes = []
    for run in sorted(path for path in RUNS.iterdir() if path.is_dir()):
        gradients, losses, masked, epochs = [], [], [], []
        spike = None
        with (run / 'metrics.jsonl').open() as handle:
            for line in handle:
                record = json.loads(line)
                if record.get('event') == 'step':
                    grad = record['grad_norm']
                    gradients.append(grad)
                    losses.append(record['loss'])
                    masked.append(record.get('masked_nodes') or 0)
                    if spike is None or grad > spike['grad_norm']:
                        spike = dict(epoch=record['epoch'], global_step=record['global_step'], grad_norm=grad,
                                     loss=record['loss'], masked_nodes=record.get('masked_nodes') or 0)
                elif record.get('event') == 'epoch_complete':
                    epochs.append(record)
        nonfinite = sum(value != value or value in (float('inf'), float('-inf')) for value in gradients + losses)
        last = epochs[-1]
        first = epochs[0]
        validation = last['validation']
        rows.append(dict(
            run=run.name, initial_train_loss=first['train_loss'], final_train_loss=last['train_loss'],
            final_pointer_ce=last['train_pointer_ce'], final_reach_bce=last['train_reach_bce'],
            final_validation_loss=validation['loss'], final_validation_exact_fs=validation['exact_fs'],
            final_validation_semantic_fs=validation['semantic_fs'], validation_loops=validation['loops'],
            validation_uses_oracle_depth=validation['uses_oracle_depth'],
            gradient_norm_mean=sum(gradients) / len(gradients), gradient_norm_median=percentile(gradients, 0.5),
            gradient_norm_p95=percentile(gradients, 0.95), gradient_norm_max=max(gradients),
            parameter_norm_final=last['parameter_norm'], gpu_max_memory_allocated=last['gpu_max_memory_allocated'],
            gpu_max_memory_reserved=last['gpu_max_memory_reserved'], epoch_seconds_mean=sum(item['seconds'] for item in epochs) / len(epochs),
            total_seconds=epochs[-1]['seconds'], epochs=len(epochs), updates=last['global_step'], nonfinite=nonfinite,
            spike_epoch=spike['epoch'], spike_step=spike['global_step'], spike_grad=spike['grad_norm'],
            spike_loss=spike['loss'], spike_masked_nodes=spike['masked_nodes']))
        if run.name == '2L256_C_seed42':
            spikes.append(dict(max_spike=spike, epoch_gradient_max=[item['gradient_norm_max'] for item in epochs],
                               epoch_loss=[item['train_loss'] for item in epochs], epoch_parameter_norm=[item['parameter_norm'] for item in epochs]))
    destination = EXPERIMENT_ROOT / 'reports' / 'formal_test_v1' / 'training_dynamics.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(dict(runs=rows, focus_2L256_C_seed42=spikes[0]), indent=2))
    print(f'wrote {destination} runs={len(rows)}', flush=True)


if __name__ == '__main__':
    main()
