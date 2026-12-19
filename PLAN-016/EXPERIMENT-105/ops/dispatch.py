"""One worker per idle H100. No training on existing run directories."""
from pathlib import Path
import subprocess as sp
import sys, time, os, json, fcntl, hashlib

BASE=Path(__file__).resolve().parents[1]
OPS=BASE/"ops"
lock=(BASE/"dispatch.lock").open("a")
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
spec=json.loads((BASE/"spec.json").read_text())
log=(BASE/"dispatch.log").open("a",buffering=1)
def info(msg):
    print(time.strftime("%F %T"),msg,file=log)

def available():
    def query(key):
        return sp.check_output(["nvidia-smi","--query-"+key,"--format=csv,noheader,nounits"],text=True).splitlines()
    devices=query("gpu=index,uuid,utilization.gpu,memory.used,name")
    used=set(query("compute-apps=gpu_uuid"))
    free={}
    for row in devices:
        index,uuid,util,mem,name=row.split(", ")
        if "H100" in name and uuid not in used and int(mem)<512 and int(util)==0:
            free[uuid]=int(index)
    return free

def identify(task):
    kind,arm,hold,seed=task
    return f"{arm}-{hold}-{seed}"
def path(task):
    kind=task[0]
    if kind=="pilot":
        return BASE/"gpu-pass"
    return BASE/"runs"/identify(task)/("trained.json" if kind=="train" else "evaluated.json")

jobs=[("train",a,h,str(s)) for s in spec["seeds"] for h in ("long","none") for a in ("C","D")]
assert len(jobs)==len(set(jobs))==28
pilot=("pilot","","","")
evals=[("evaluate",*t[1:]) for t in jobs]
running={}
previous=set()
fail=False
info("start, no per-user card cap, two consecutive idle checks")
while True:
    for uuid,(task,p,idx) in list(running.items()):
        if p.poll() is None:
            continue
        del running[uuid]
        if p.returncode==0 and task==pilot:
            path(pilot).open("x").write("PASS\n")
        if p.returncode!=0 or not path(task).is_file():
            fail=True
        info(f"GPU {idx} {task} exit {p.returncode}, receipt={path(task).is_file()}")
    pending=[t for t in jobs if not path(t).exists()]
    waiting=[t for t in evals if not path(t).exists()]
    active={v[0] for v in running.values()}
    stopped=fail or (BASE/"PAUSE").exists()
    tmp=BASE/"state.tmp"
    tmp.write_text(json.dumps(dict(time=time.time(),passed_gpu=path(pilot).exists(),trained=28-len(pending),
        evaluated=28-len(waiting),running={str(i):t for t,p,i in running.values()},paused=stopped)))
    tmp.replace(BASE/"state.json")
    if not running and (stopped or not waiting and not pending):
        info("stopped" if stopped else "complete")
        sys.exit(int(fail))
    if stopped:
        time.sleep(10)
        continue
    candidates=[pilot] if not path(pilot).exists() else pending+[t for t in waiting
        if path(("train",*t[1:])).exists() and (OPS/"ready").exists()]
    candidates=[t for t in candidates if t not in active]
    if candidates:
        try:
            free=available()
        except (ValueError,sp.CalledProcessError) as e:
            info(str(e))
            free={}
        for uuid,index in free.items():
            if not candidates or uuid in running or uuid not in previous:
                continue
            task=candidates.pop(0)
            kind,*args=task
            if kind=="train" and path(task).parent.exists():
                info("incomplete run, manual review "+identify(task))
                fail=True
                break
            cmd=[sys.executable,"-B",str(BASE/"worker.py"),kind,*args]
            if kind=="evaluate":
                target=OPS/"evaluate.py"
                if hashlib.sha256(target.read_bytes()).hexdigest()!=(OPS/"ready").read_text().strip():
                    info("evaluation code mismatch")
                    fail=True
                    break
                cmd=[sys.executable,"-B",str(target),*args]
            with (BASE/(kind+"-"+identify(task)+".log")).open("a") as f:
                p=sp.Popen(cmd,stdout=f,stderr=sp.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,
                    OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1"))
            info(f"GPU {index} {task} pid={p.pid}")
            running[uuid]=(task,p,index)
        previous=set(free)-set(running)
    else:
        previous=set()
    time.sleep(10)
