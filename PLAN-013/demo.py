"""H100 queue for the six 2L16H128 mod-23 runs paired by seed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
HISTORICAL = HERE.parent / "experiments/data/Tr32Test128-ADD"
JOBS = (("D", "write"), ("D", "read"), ("C", "clean"),
        ("A", "clean"), ("B", "write"), ("B", "read"))


def run_one(args, group, site, epoch, gpu, lock_fd):
    name = f"{group}-{site}-2L16H128-s{args.seed}"
    out = args.out / name
    command = [sys.executable, "-u", str(HERE / "train.py"), "--group", group,
               "--site", site, "--seed", str(args.seed), "--epochs", str(epoch),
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0],
                        help="One to three allocated CUDA device indices, relative to CUDA_VISIBLE_DEVICES.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-data", type=Path, default=HISTORICAL / "train_data.pt")
    parser.add_argument("--ood-data", type=Path, default=HISTORICAL / "val_data.pt")
    parser.add_argument("--id-data", type=Path, help="Default: generate the fixed independent N32 split once.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100,
                        help="Cumulative budget. All six jobs publish matched early checkpoints.")
    parser.add_argument("--microbatch", type=int, default=32,
                        help="Physical batch; 32 equals the effective batch, so updates need no accumulation.")
    parser.add_argument("--eval-batch", type=int, default=32)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if (len(args.gpus) not in (1, 2, 3) or len(set(args.gpus)) != len(args.gpus)
            or min(args.gpus) < 0 or min(args.epochs, args.microbatch, args.eval_batch) < 1):
        parser.error("provide one to three distinct allocated GPU indices and positive budgets")
    stages = [args.epochs]
    if args.dry_run:
        for epoch in stages:
            for group, site in JOBS:
                print(f"through epoch {epoch}: {group}-{site}-2L16H128-s{args.seed}")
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
        for epoch in stages:
            with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
                futures = [pool.submit(run_one, args, group, site, epoch,
                                       args.gpus[index % len(args.gpus)], lock.fileno())
                           for index, (group, site) in enumerate(JOBS)]
                for future in futures:
                    future.result()


if __name__ == "__main__":
    main()
