"""PLAN-014 stage-1 dispatcher: run the ten clean baselines as GPUs free up.

One (seed, cell) job per card, at most ``--max-cards`` cards ours at a time.
Each job chains: train -> verify the epoch-10 checkpoint -> val_id diagnostics.
Jobs are resumable: training is skipped when ``last.pt`` already passes the
checkpoint check, diagnostics are skipped when ``val-diagnostics`` exists.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CELLS = (("A-cls", "A", "classification", 1.0),
         ("C0-cls", "C0", "classification", 1.0),
         ("C-cls", "C", "classification", 1.0),
         ("A-reg", "A", "regression", 100.0),
         ("C-reg", "C", "regression", 100.0))


def log(message):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def gpu_state():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    rows = []
    for line in out.stdout.strip().splitlines():
        index, used, util = (part.strip() for part in line.split(","))
        rows.append((int(index), int(used), int(util)))
    return rows


def free_cards(busy, min_free_mib):
    return [i for i, used, _ in gpu_state() if i not in busy and used < min_free_mib]


def checkpoint_ok(run, seed, arm, head, epochs):
    last = run / "last.pt"
    if not last.is_file():
        return False, "no last.pt"
    check = f"""
import sys, torch
from pathlib import Path
run = Path({str(run)!r})
last = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
states = last["optimizer"]["state"]
ok = (last["epoch"] == {epochs} and last["seed"] == {seed}
      and last["config"]["arm"] == {arm!r} and last["config"]["distance_head_type"] == {head!r}
      and bool(last["model"]) and bool(last["optimizer"]["param_groups"]) and bool(states)
      and all({{"exp_avg", "exp_avg_sq", "step"}} <= s.keys() for s in states.values())
      and last["scheduler"]["last_epoch"] == {epochs * 625}
      and all((run / n).is_file() for n in ("warmup.pt", "best_id.pt")))
print("OK" if ok else "BAD")
"""
    code = subprocess.run([sys.executable, "-c", check], capture_output=True, text=True)
    return ("OK" in code.stdout), (code.stdout.strip() or code.stderr.strip())


def run_job(args, job, gpu):
    seed, cell, arm, head, scale = job
    run = args.runs / cell / f"seed-{seed}"
    run.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
               OMP_NUM_THREADS=str(args.threads), PLAN014_THREADS=str(args.threads))
    handle = (args.runs / f"{cell}-seed{seed}.log").open("a", encoding="utf-8")
    handle.write(f"\n# {time.strftime('%Y-%m-%d %H:%M:%S')} GPU {gpu}\n")
    ok, why = checkpoint_ok(run, seed, arm, head, args.epochs)
    if ok:
        log(f"GPU {gpu} {cell}-s{seed}: checkpoint already valid, skip training")
    else:
        command = [sys.executable, "-B", str(HERE / "stage1_train.py"),
                   "--cache", str(args.cache), "--out", str(run),
                   "--arm", arm, "--distance-head-type", head,
                   "--classification-channel", "codebook",
                   "--num-distance-classes", str(args.k), "--readout-scale", str(scale),
                   "--dist-enc", "scalar_fourier", "--layers-per-round", "2",
                   "--d-model", "256", "--n-heads", "4", "--ffn-mult", "4",
                   "--feedback-grad", "detach", "--teacher-forcing-steps", "1563",
                   "--lr", "0.001", "--epochs", str(args.epochs), "--batch-size", "32",
                   "--seed", str(seed), "--device", "cuda"]
        log(f"GPU {gpu} {cell}-s{seed}: train -> {run}")
        result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, env=env)
        if result.returncode != 0:
            handle.close()
            return False, f"training exit {result.returncode}"
        ok, why = checkpoint_ok(run, seed, arm, head, args.epochs)
        if not ok:
            handle.close()
            return False, f"checkpoint check failed: {why}"
        log(f"GPU {gpu} {cell}-s{seed}: checkpoint verified")
    diagnostics = run / "val-diagnostics"
    if not diagnostics.exists():
        command = [sys.executable, "-B", str(HERE / "stage1_codebook_eval.py"),
                   "--checkpoint", str(run / "best_id.pt"), "--cache", str(args.cache),
                   "--out", str(diagnostics), "--batch-size", "32", "--device", "cuda"]
        log(f"GPU {gpu} {cell}-s{seed}: val_id diagnostics")
        result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, env=env)
        if result.returncode != 0:
            handle.close()
            return False, f"diagnostics exit {result.returncode}"
        log(f"GPU {gpu} {cell}-s{seed}: diagnostics done")
    handle.close()
    return True, "done"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1234])
    parser.add_argument("--max-cards", type=int, default=3)
    parser.add_argument("--min-free-mib", type=int, default=4000)
    parser.add_argument("--poll-seconds", type=int, default=15)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--max-hours", type=float, default=48.0)
    args = parser.parse_args()
    args.runs.mkdir(parents=True, exist_ok=True)
    queue = [(seed, *cell) for seed in args.seeds for cell in CELLS]
    pending = list(queue)
    attempts = {}
    running = {}
    started = time.time()
    log(f"dispatching {len(pending)} jobs, max {args.max_cards} cards")
    while pending or running:
        if (time.time() - started) / 3600 > args.max_hours:
            log("max-hours reached; stopping")
            break
        freed = []
        for gpu in list(running):
            process, job = running[gpu]
            if process.poll() is None:
                continue
            ok, why = process.result
            del running[gpu]
            freed.append(gpu)
            log(f"GPU {gpu} freed: {job[1]}-s{job[0]} -> {why}")
            if not ok and attempts.get(job, 0) < args.retries:
                attempts[job] = attempts.get(job, 0) + 1
                pending.insert(0, job)
                log(f"requeue {job[1]}-s{job[0]} attempt {attempts[job]}")
        # A card we already hold stays ours: refill it before considering any other card.
        candidates = [g for g in freed if g not in running]
        candidates += [g for g in free_cards(set(running), args.min_free_mib) if g not in candidates]
        for gpu in candidates:
            if len(running) >= args.max_cards or not pending:
                break
            job = pending.pop(0)
            process = _Job(args, job, gpu)
            running[gpu] = (process, job)
        (args.runs / "dispatch-state.json").write_text(json.dumps(dict(
            pending=[list(j) for j in pending],
            running={str(g): list(j) for g, (_, j) in running.items()},
            attempts={str(list(k)): v for k, v in attempts.items()}), indent=1), encoding="utf-8")
        time.sleep(args.poll_seconds)
    log("dispatcher done")


class _Job:
    """A background thread running one (seed, cell) chain."""

    def __init__(self, args, job, gpu):
        import threading
        self._box = {"ok": False, "why": "not finished"}
        box = self._box

        def worker():
            try:
                ok, why = run_job(args, job, gpu)
            except Exception as exc:  # keep the dispatcher alive
                ok, why = False, f"exception: {exc!r}"
            box.update(ok=ok, why=why)

        self.thread = threading.Thread(target=worker, daemon=True)
        self.thread.start()

    @property
    def result(self):
        return self._box["ok"], self._box["why"]

    def poll(self):
        return None if self.thread.is_alive() else 0


if __name__ == "__main__":
    main()
