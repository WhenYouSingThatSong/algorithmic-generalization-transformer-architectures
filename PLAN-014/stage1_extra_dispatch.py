"""Supervisor for the extra-seed jobs: up to N GPUs, keep a card once it is ours."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN = HERE.parent
SEEDS = [2025, 2026, 7, 7777, 2024]
CLEAN = ("A-cls", "C0-cls", "C-cls", "A-reg", "C-reg")
TF = ("A-cls", "C-cls")


def log(message):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def state():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    rows = []
    for line in out.stdout.strip().splitlines():
        i, m, u = (part.strip() for part in line.split(","))
        rows.append((int(i), int(m), int(u)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--max-cards", type=int, default=3)
    ap.add_argument("--max-used-mib", type=int, default=45000,
                    help="A card is usable when its used memory is below this.")
    ap.add_argument("--poll", type=int, default=15)
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--out", type=Path, default=PLAN / "tmp/plan014-extra")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [("clean", c, s) for s in a.seeds for c in CLEAN] + \
           [("tf", c, s) for s in a.seeds for c in TF]
    running, attempts, started = {}, {}, time.time()
    log(f"dispatch {len(jobs)} jobs, max {a.max_cards} cards")
    while jobs or running:
        for gpu in list(running):
            process, job = running[gpu]
            if process.poll() is None:
                continue
            del running[gpu]
            code = process.returncode
            log(f"GPU {gpu} freed: {job[1]}-s{job[2]} exit {code}")
            if code not in (0,) and attempts.get(job, 0) < a.retries:
                attempts[job] = attempts.get(job, 0) + 1
                jobs.insert(0, job)
                log(f"requeue {job[1]}-s{job[2]}")
        free = [i for i, m, _ in sorted(state(), key=lambda r: (r[2], r[1]))
                if i not in running and m < a.max_used_mib]
        for gpu in free:
            if len(running) >= a.max_cards or not jobs:
                break
            job = jobs.pop(0)
            command = [sys.executable, "-B", str(HERE / "stage1_extra_run.py"),
                       "--kind", job[0], "--cell", job[1], "--seed", str(job[2])]
            handle = (a.out / f"{job[0]}-{job[1]}-s{job[2]}.log").open("a")
            env = dict(__import__("os").environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="2")
            process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, env=env)
            running[gpu] = (process, job)
            log(f"GPU {gpu} -> {job[0]} {job[1]}-s{job[2]}")
        (a.out / "state.json").write_text(json.dumps(
            dict(pending=[list(j) for j in jobs], running={str(g): list(j) for g, (_, j) in running.items()}), indent=1),
            encoding="utf-8")
        time.sleep(a.poll)
    log("dispatch done")


if __name__ == "__main__":
    main()
