"""Schedule six 2L16H128 mod-23 arms per seed on the allocated GPUs."""
import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
HISTORICAL = HERE.parent / "experiments/data/Tr32Test128-ADD"
JOBS = (("D", "write"), ("D", "read"), ("C", "clean"),
        ("A", "clean"), ("B", "write"), ("B", "read"))


def run_one(args, seed, epoch, group, site, gpu, lock_fd):
    name = f"{group}-{site}-2L16H128-s{seed}"
    out = args.out / name
    command = [sys.executable, "-u", str(HERE / "train.py"), "--group", group,
               "--site", site, "--seed", str(seed), "--epochs", str(epoch),
               "--device", f"cuda:{gpu}", "--microbatch", str(args.microbatch),
               "--eval-batch", str(args.eval_batch), "--train-data", str(args.train_data),
               "--id-data", str(args.id_data), "--ood-data", str(args.ood_data), "--out", str(out)]
    if (out / "last.pt").exists() or (out / "run.json").exists():
        command.append("--resume")
    print(f"{name} -> epoch {epoch}, cuda:{gpu}", flush=True)
    with (args.out / f"{name}.log").open("a", encoding="utf-8") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True,
                       pass_fds=(lock_fd,))
    history = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    row = next(r for r in history if r["epoch"] == epoch)
    print(f"{name} epoch {epoch}: clean ID graphs {row['id']['graph_values_correct']}/{row['id']['graphs']}, "
          f"OOD graphs {row['ood']['graph_values_correct']}/{row['ood']['graphs']}, "
          f"applied slots/100 = {row['train']['slots_per_100']:.2f}", flush=True)


def run_queue(args, jobs, lock_fd):
    """Return a GPU to the queue only after its own training process exits."""
    jobs = deque(jobs)
    available = deque(args.gpus)
    running = {}
    with ThreadPoolExecutor(max_workers=len(available)) as pool:
        while jobs or running:
            while jobs and available:
                gpu = available.popleft()
                future = pool.submit(run_one, args, *jobs.popleft(), gpu, lock_fd)
                running[future] = gpu
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()
                available.append(running.pop(future))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0],
                        help="Allocated CUDA device indices, relative to CUDA_VISIBLE_DEVICES; one job per GPU.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-data", type=Path, default=HISTORICAL / "train_data.pt")
    parser.add_argument("--ood-data", type=Path, default=HISTORICAL / "val_data.pt")
    parser.add_argument("--id-data", type=Path, help="Default: generate the fixed independent N32 split once.")
    parser.add_argument("--seed", "--seeds", dest="seeds", type=int, nargs="+", default=[42],
                        help="Seeds in queue order. Each seed has six arms under the same --out.")
    parser.add_argument("--epochs", type=int, nargs="+", default=[100],
                        help="Cumulative epochs: one target for all seeds, or one per seed in order.")
    parser.add_argument("--resume-seeds", type=int, nargs="+", default=[],
                        help="Require existing last.pt for all six arms of these seeds before starting.")
    parser.add_argument("--microbatch", type=int, default=32,
                        help="Physical batch; 32 equals the effective batch, so updates need no accumulation.")
    parser.add_argument("--eval-batch", type=int, default=32)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
        parser.error("provide distinct nonnegative allocated GPU indices")
    if len(set(args.seeds)) != len(args.seeds) or not set(args.resume_seeds) <= set(args.seeds):
        parser.error("seeds must be distinct and --resume-seeds must be in the queue")
    if min(args.epochs) < 1 or min(args.microbatch, args.eval_batch) < 1:
        parser.error("epochs and batch sizes must be positive")
    budgets = args.epochs * len(args.seeds) if len(args.epochs) == 1 else args.epochs
    if len(budgets) != len(args.seeds):
        parser.error("provide one --epochs target or one target per seed")
    jobs = [(seed, epoch, group, site) for seed, epoch in zip(args.seeds, budgets)
            for group, site in JOBS]
    if args.dry_run:
        for seed, epoch, group, site in jobs:
            print(f"through epoch {epoch}: {group}-{site}-2L16H128-s{seed}")
        return

    import fcntl
    import torch

    if max(args.gpus) >= torch.cuda.device_count():
        parser.error("a requested index is outside the visible CUDA allocation")
    for path in (args.train_data, args.ood_data):
        if not path.is_file():
            parser.error(f"missing dataset {path}; supply its server path (see README)")
    args.out.mkdir(parents=True, exist_ok=True)
    # Children keep the same advisory lock if a launcher is interrupted mid-run.
    with (args.out / ".queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"queue already active under {args.out}")
        for seed in args.resume_seeds:
            for group, site in JOBS:
                last = args.out / f"{group}-{site}-2L16H128-s{seed}" / "last.pt"
                if not last.is_file():
                    parser.error(f"missing required resume checkpoint: {last}")
        if args.id_data is None:
            args.id_data = args.out / "id-n32-seed13001.pt"
            if not args.id_data.exists():
                subprocess.run([sys.executable, str(HERE / "prepare_data.py"),
                                "--output", str(args.id_data)], check=True, pass_fds=(lock.fileno(),))
        if not args.id_data.is_file():
            parser.error(f"missing ID dataset {args.id_data}")
        for path, expected in ((args.train_data, 50000), (args.id_data, 1000), (args.ood_data, 1000)):
            split = torch.load(path, map_location="meta", weights_only=True)
            if len(split["tokenized_dataset"]) != expected or len(split["dataset_info"]) != expected:
                parser.error(f"{path}: expected {expected} graphs for the demo")
            del split
        run_queue(args, jobs, lock.fileno())


if __name__ == "__main__":
    main()
