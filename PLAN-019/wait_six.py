"""Linux only. Wait for idle H100s; run PLAN-019 first six once, never resume."""
import argparse
import concurrent.futures as futures
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from first_six import CASES, SAVES, SOURCES, digest, source_hashes

HERE = Path(__file__).resolve().parent
POLL = 45
LIMIT = 3
ORDER = ("F1-17", "F3-17", "F5-17", "F7-17", "F1-18", "F1-19")
assert sorted(ORDER) == sorted(CASES)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def record(path, **fields):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(dict(utc=now(), **fields), indent=2), encoding="utf8")
    tmp.replace(path)


def query(kind, fields):
    rows = subprocess.check_output(["nvidia-smi", f"--query-{kind}={fields}",
                                    "--format=csv,noheader,nounits"], text=True, timeout=20)
    return list(csv.reader(rows.splitlines(), skipinitialspace=True))


def idle():
    cards = query("gpu", "index,uuid,name,memory.used,utilization.gpu")
    busy = {uuid for uuid, pid in query("compute-apps", "gpu_uuid,pid")}
    return {uuid: int(i) for i,uuid,name,used,util in cards if "H100" in name
            and uuid not in busy and int(used)<512 and int(util)<=3}


def run_case(root, case, uuid, index, lease):
    with lease:
        folder = root/case
        folder.mkdir()
        status = folder/"state.json"
        train = folder/"train"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, PYTHONUNBUFFERED="1",
                   OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
        common = dict(case=case, gpu=index, uuid=uuid, started=now())
        def execute(name, script, *args):
            if source_hashes()!=SOURCES:
                raise RuntimeError("Source changed")
            with (folder/f"{name}.log").open("x") as log:
                with subprocess.Popen([sys.executable,"-u",str(HERE/script),*map(str,args)],
                                      env=env, stdout=log, stderr=subprocess.STDOUT) as proc:
                    record(status, **common, phase=name, pid=proc.pid)
                    code = proc.wait()
                    if code:
                        raise RuntimeError(f"{case}/{name} exited {code}")
        try:
            execute("training", "first_six.py", "train", "--case", case, "--out", train)
            execute("audit", "review.py", "windows", train, "--csv", folder/"windows.csv")
            checkpoints = {}
            for step in SAVES:
                cp = train/f"step-{step}.pt"
                out = folder/f"dev-{step}"
                execute(f"freeze-{step}", "frozen.py", "--case",case,"--checkpoint",cp,"--out",out)
                meta = json.loads((out/"manifest.json").read_text())
                if meta["step"]!=step or meta["checkpoint"]!=digest(cp):
                    raise RuntimeError("Unexpected checkpoint")
                for filename, sha in json.loads((out/"done.json").read_text()).items():
                    if digest(out/filename)!=sha:
                        raise RuntimeError("Bad evaluation checksum")
                checkpoints[step] = meta["checkpoint"]
            record(status, **common, phase="completed", checkpoints=checkpoints)
        except Exception as exc:
            record(status, **common, phase="failed", error=repr(exc))
            raise


def dispatch(root):
    if os.environ.get("CUDA_VISIBLE_DEVICES") is not None:
        raise RuntimeError("Refuse to override an existing GPU allocation")
    root.mkdir(parents=True,exist_ok=False)
    pending, finished, failed = list(ORDER), [], {}
    active = {}
    previous = set()
    record(root/"run.json", order=ORDER, poll=POLL, concurrency=LIMIT, sources=SOURCES,
           scripts={p.name:digest(p) for p in HERE.glob("*.py")}, python=sys.executable,
           pid=os.getpid(), revision=(HERE.parent/"REVISION").read_text().strip())
    state = root/"queue.json"
    with futures.ThreadPoolExecutor(max_workers=LIMIT) as pool:
        while True:
            for job in list(active):
                if job.done():
                    case = active.pop(job)["case"]
                    if job.exception():
                        failed[case] = repr(job.exception())
                    else:
                        finished.append(case)
            stop = failed or (root/"STOP").exists()
            if not active and (stop or not pending):
                phase = "failed" if failed else "paused" if pending else "completed"
                record(state, phase=phase, finished=finished, failed=failed, pending=pending)
                print(now(),phase,finished,failed,flush=True)
                return 1 if failed else 0
            available = {}
            if pending and not stop and len(active)<LIMIT:
                try:
                    available = idle()
                    for uuid, idx in sorted(available.items(),key=lambda x:x[1]):
                        if not pending or len(active)>=LIMIT or any(job.done() for job in active):
                            break
                        if uuid not in previous or uuid in {a["uuid"] for a in active.values()}:
                            continue
                        lease = (root.parent/f"p019-{uuid}.lock").open("a")
                        try:
                            fcntl.flock(lease, fcntl.LOCK_EX|fcntl.LOCK_NB)
                        except BlockingIOError:
                            lease.close()
                            continue
                        if uuid not in idle() or (root/"STOP").exists():
                            lease.close()
                            continue
                        case = pending.pop(0)
                        job = pool.submit(run_case,root,case,uuid,idx,lease)
                        active[job] = dict(case=case,uuid=uuid,gpu=idx)
                        print(now(), "launch",case,idx,flush=True)
                except (subprocess.SubprocessError, ValueError, OSError) as exc:
                    print(now(),"poll error",repr(exc),flush=True)
                    available = {}
            previous = set(available)
            phase = "draining" if stop else "running" if active else "waiting"
            record(state,phase=phase,finished=finished,failed=failed,pending=pending,
                   active=list(active.values()),idle=list(available.values()))
            time.sleep(POLL)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--launch", type=Path, help="new output directory; omission is read-only")
    opts=p.parse_args()
    if opts.launch is None:
        print("idle snapshot only",idle(),ORDER,SAVES)
    else:
        sys.exit(dispatch(opts.launch.resolve()))
