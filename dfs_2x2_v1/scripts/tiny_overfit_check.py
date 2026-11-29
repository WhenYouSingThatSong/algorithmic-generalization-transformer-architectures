"""CPU learnability gate: can each group memorize a few small DFS traces?

Not an experiment result: tiny n, few graphs, no held-out data.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict

import torch

EXPERIMENT_ROOT: Path = Path(__file__).resolve().parents[1]
for folder in ('data', 'models'):
    sys.path.insert(0, str(EXPERIMENT_ROOT / folder))
from build_model import build_model  # noqa: E402
from clrs_dfs_extract import concatenate_chunks, stream_clrs_dfs  # noqa: E402
from dfs_corruption import CorruptionConfig  # noqa: E402
from dfs_evaluation import run_free_rollout  # noqa: E402
from dfs_looped_model import FeedbackOptions  # noqa: E402
from dfs_rollout import run_windows  # noqa: E402

TINY_SEED: int = 994000


def load_tiny_batch(node_count: int, graphs: int) -> Dict[str, torch.Tensor]:
    arrays = concatenate_chunks(list(stream_clrs_dfs(node_count, graphs, TINY_SEED + node_count, graphs)))
    return {k: torch.from_numpy(v.astype('int64') if v.dtype.kind in 'iu' else v) for k, v in arrays.items()}


def train_group(group_name: str, batch: Dict[str, torch.Tensor], arguments: argparse.Namespace) -> Dict[str, object]:
    torch.manual_seed(0)
    options = FeedbackOptions(continuous_feedback=arguments.continuous_feedback,
                              discrete_gradient=arguments.discrete_gradient)
    model = build_model(group_name, options=options)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    generator = torch.Generator().manual_seed(1)
    corruption = CorruptionConfig()
    start = time.time()
    for update in range(arguments.updates):
        model.train()
        offset = int(torch.randint(arguments.window, (1,), generator=generator))
        result = run_windows(model, batch, arguments.window, offset, corruption, generator)
        optimizer.zero_grad()
        result.loss.backward()
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), arguments.clip))
        optimizer.step()
        if arguments.log_every and update % arguments.log_every == 0:
            print(json.dumps(dict(group=group_name, update=update, loss=round(float(result.loss), 4),
                                  gradient_norm=round(gradient_norm, 2),
                                  field_losses={k: round(v, 4) for k, v in result.field_losses.items()})), flush=True)
    rollout = run_free_rollout(model, batch)
    return dict(group=group_name, options=vars(options) if hasattr(options, '__dict__') else str(options),
                clip=arguments.clip, final_window_loss=float(result.loss), seconds=round(time.time() - start, 1),
                free_rollout_final_core_exact=rollout.final_core_exact / rollout.graphs,
                free_rollout_trace_exact=rollout.core_trace_exact / rollout.graphs,
                free_rollout_final_pi_exact=rollout.final_pi_exact / rollout.graphs)


def main(arguments: argparse.Namespace) -> None:
    torch.set_num_threads(arguments.threads)
    batch = load_tiny_batch(arguments.n, arguments.graphs)
    for group_name in arguments.groups:
        print(json.dumps(train_group(group_name, batch, arguments)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=6)
    parser.add_argument('--graphs', type=int, default=8)
    parser.add_argument('--updates', type=int, default=400)
    parser.add_argument('--window', type=int, default=8)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--groups', nargs='+', default=['A', 'B', 'C', 'D'])
    parser.add_argument('--log-every', type=int, default=0)
    parser.add_argument('--continuous-feedback', default='soft_fields_plus_hidden')
    parser.add_argument('--discrete-gradient', default='straight_through')
    parser.add_argument('--clip', type=float, default=float('inf'))
    main(parser.parse_args())
