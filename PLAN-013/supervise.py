"""Long-running supervisor: dispatch PLAN-013 training onto GPUs as they free up.

At most ``--max-cards`` cards are ours at any moment, one training process per
card. A card counts as free when its used memory is below ``--min-free-mib``
and we are not already using it. Jobs are resumable: an arm is (re)launched with
``--resume`` whenever its ``last.pt`` exists, so a preempted card loses at most
the epoch it was in.

Usage (background):
  nohup python PLAN-013/supervise.py --out tmp/runs/plan013-small-s42 \
      --seeds 1234 --epochs 100 --max-cards 3 > .../supervisor.log 2>&1 &
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOBS = (("D", "write"), ("D", "read"), ("C", "clean"),
        ("A", "clean"), ("B", "write"), ("B", "read"))


def log(message):
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


def gpu_state():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    rows = []
    for line in out.stdout.strip().splitlines():
        index, used, util = (part.strip() for part in line.split(","))
        rows.append((int(index), int(used), int(util)))
    return rows


def free_cards(busy, min_free_mib):
    return [index for index, used, _ in gpu_state()
            if index not in busy and used < min_free_mib]


def arm_dir(out, seed, group, site):
    return out / f"{group}-{site}-2L16H128-s{seed}"


def completed_epochs(path):
    metrics = path / "metrics.json"
    if not metrics.is_file():
        return 0
    try:
        return len(json.loads(metrics.read_text(encoding="utf-8")))
    except (json.JSONDecodeError, OSError):
        return 0


def launch(out, seed, group, site, target, gpu, args, logdir):
    path = arm_dir(out, seed, group, site)
    path.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", str(HERE / "train.py"),
               "--group", group, "--site", site, "--seed", str(seed),
               "--epochs", str(target), "--device", "cuda:0",
               "--microbatch", str(args.microbatch), "--eval-batch", str(args.eval_batch),
               "--train-data", str(args.train_data), "--id-data", str(args.id_data),
               "--ood-data", str(args.ood_data), "--out", str(path)]
    if (path / "last.pt").is_file():
        command.append("--resume")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
               OMP_NUM_THREADS=str(args.threads), PLAN013_THREADS=str(args.threads))
    handle = (logdir / f"{group}-{site}-s{seed}.launch.log").open("a", encoding="utf-8")
    handle.write(f"\n# {time.strftime('%Y-%m-%d %H:%M:%S')} GPU {gpu}: {shlex.join(command)}\n")
    handle.flush()
    process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, env=env)
    return process, handle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--epochs", type=int, nargs="+", required=True)
    parser.add_argument("--max-cards", type=int, default=3)
    parser.add_argument("--min-free-mib", type=int, default=4000)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--train-data", type=Path,
                        default=HERE.parent / "experiments/data/Tr32Test128-ADD/train_data.pt")
    parser.add_argument("--ood-data", type=Path,
                        default=HERE.parent / "experiments/data/Tr32Test128-ADD/val_data.pt")
    parser.add_argument("--id-data", type=Path)
    parser.add_argument("--microbatch", type=int, default=32)
    parser.add_argument("--eval-batch", type=int, default=32)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-hours", type=float, default=72.0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.id_data is None:
        args.id_data = args.out / "id-n32-seed13001.pt"
    if not args.id_data.is_file():
        parser.error(f"missing ID split: {args.id_data}")
    logdir = args.out / "supervisor"
    logdir.mkdir(exist_ok=True)
    budgets = args.epochs * len(args.seeds) if len(args.epochs) == 1 else args.epochs
    if len(budgets) != len(args.seeds):
        parser.error("provide one --epochs target or one per seed")
    queue = [(seed, target, group, site) for seed, target in zip(args.seeds, budgets)
             for group, site in JOBS]
    attempts = {}
    running = {}          # gpu -> (process, handle, job)
    started = time.time()
    log(f"supervisor start: {len(queue)} jobs, max {args.max_cards} cards, poll {args.poll_seconds}s")
    while queue or running:
        if (time.time() - started) / 3600 > args.max_hours:
            log("max-hours reached; stopping")
            for gpu, (process, handle, job) in running.items():
                process.terminate()
                handle.close()
            break
        for gpu in list(running):
            process, handle, job = running[gpu]
            code = process.poll()
            if code is None:
                continue
            handle.close()
            seed, target, group, site = job
            done = completed_epochs(arm_dir(args.out, seed, group, site))
            log(f"GPU {gpu} freed: {group}-{site}-s{seed} exited {code}, epochs {done}/{target}")
            del running[gpu]
            if done < target and attempts.get(job, 0) < args.retries:
                attempts[job] = attempts.get(job, 0) + 1
                queue.insert(0, job)
                log(f"requeue {group}-{site}-s{seed} (attempt {attempts[job]})")
        for gpu in free_cards(set(running), args.min_free_mib):
            if len(running) >= args.max_cards or not queue:
                break
            job = queue.pop(0)
            seed, target, group, site = job
            if completed_epochs(arm_dir(args.out, seed, group, site)) >= target:
                log(f"skip {group}-{site}-s{seed}: already at {target}")
                continue
            process, handle = launch(args.out, seed, group, site, target, gpu, args, logdir)
            running[gpu] = (process, handle, job)
            done = completed_epochs(arm_dir(args.out, seed, group, site))
            log(f"GPU {gpu} -> {group}-{site}-s{seed} target {target} (from {done})")
        (logdir / "state.json").write_text(json.dumps(dict(
            queue=[list(item) for item in queue],
            running={str(gpu): list(job) for gpu, (_, _, job) in running.items()},
            attempts={str(list(k)): v for k, v in attempts.items()}), indent=1), encoding="utf-8")
        time.sleep(args.poll_seconds)
    log("supervisor done")


if __name__ == "__main__":
    main()