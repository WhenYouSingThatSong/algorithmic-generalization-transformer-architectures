"""PLAN-019. Linux sidecar for frozen clean extrapolation, no optimizer or training.
Run with PYTHONPATH pointing at the published PLAN-019 source snapshot.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

import first_six as base
import measure
import protocol
import review
from wait_six import idle, now, record

COUNT, CHUNK, STREAM = 256, 64, 8190
SPLIT = "length-test"
BANDS = {"main": measure.LENGTHS[:16], "long": measure.LENGTHS[16:]}
ORDER = [f"{group}-{s}" for group_pair in (("F1","F2"),("F3","F4"),("F5","F6"),
          ("F7","F8"),("F10","F11"),("F13","F9","F12","P1","K1"))
         for s in (17,18,19) for group in group_pair]
POLL = 45
LIMIT = 2
SCRIPT = Path(__file__).resolve()


def lengths(case, band):
    if band == "recheck":
        return measure.recheck_lengths(protocol.recipe(case)["cap"])
    return BANDS[band]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def folder(case):
    return (first if case in base.CASES else second)/case


def snapshot():
    src = Path(base.__file__).resolve().parent
    return {"program":base.digest(SCRIPT), "revision":(src.parent/"REVISION").read_text().strip(),
            "measure":base.digest(measure.__file__),
            "python":sys.executable, "torch":str(torch.__version__),
            "scripts":{p.name:base.digest(p) for p in src.glob("*.py")}}


def checkpoint(case):
    d = folder(case)
    state = read(d/"state.json")
    cp = d/"train/step-100000.pt"
    sha = state["checkpoints"]["100000"]
    check(state["phase"]=="completed" and state["case"]==case, case)
    check(read(d/"train/done.json")==dict(case=case, updates=100000, final=sha),case)
    check(read(d/"dev-100000/manifest.json")["checkpoint"]==sha,case)
    check(base.digest(cp)==sha==cp.with_suffix(".sha256").read_text().strip(),case)
    return cp,sha


def fingerprint(tokens,trace):
    return hashlib.sha256(tokens.tobytes()+trace.tobytes()).hexdigest()


def question_hashes():
    out = {}
    for case in ("F1-17","P1-17","K1-17"):
        w = protocol.world(protocol.recipe(case)["task"])
        ns = measure.LENGTHS
        if SPLIT == "length-recheck":
            ns = measure.recheck_lengths(24 if case.startswith("F") else 12)
        for n in ns:
            q = w.sample(torch.full((COUNT,),n),base.generator(STREAM*10000+n))
            x,y = q.tokens,q.trace
            check(x.shape==y.shape==(COUNT,n) and torch.equal(x[:,0],y[:,0]),(case,n))
            op = x[:,1:]-w.operator_offset
            check(int(op.min())>=0 and int(op.max())<w.transitions.shape[1],(case,n))
            check(torch.equal(w.transitions[y[:,:-1],op],y[:,1:]),(case,n))
            out[f"{case[0]}-{n}"] = fingerprint(x.numpy(),y.numpy())
    return out


def validate(path,case,ns,sha,questions):
    m = review.verified(path)
    check(m["step"]==100000 and m["checkpoint"]==sha and m["spec"]["case"]==case,case)
    check(m["stream"]==STREAM and m["split"]==SPLIT and m["chunk"]==CHUNK,case)
    check(m["measure"]==base.digest(measure.__file__),"evaluation source mismatch")
    check(m["options"]==dict(clean_n=list(ns),clean_size=COUNT),case)
    with (path/"clean.csv").open() as f:
        lines = list(csv.DictReader(f))
    rows = []
    offset = 0
    for n in ns:
        with np.load(path/f"clean-{n}.npz",allow_pickle=False) as a:
            x,y,p,margin = (a[k] for k in ("tokens","trace","pred","margin"))
        check(fingerprint(x,y)==questions[f"{case[0]}-{n}"],(case,n,"questions"))
        h = max(3*n,n+12,36)
        check(p.shape==margin.shape==(h,COUNT) and np.isfinite(margin).all(),(case,n,"shape"))
        correct = p==y[:,-1]
        choices = np.bincount(p[n-1])
        counts = correct.sum(axis=1)
        for i,hits in enumerate(counts):
            row = lines[offset+i]
            check((int(row["n"]),int(row["t"]),int(row["correct"]),int(row["count"]))==
                  (n,i+1,int(hits),COUNT),(case,n,i))
        offset += h
        for t in sorted({n//2,n,(5*n+3)//4,3*n//2,2*n,3*n,n+2,n+10,12,24,36}):
            rows.append(dict(case=case,seed=m["spec"]["seed"],cap=m["spec"]["cap"],
                             length_ood=int(n>m["spec"]["cap"]),n=n,t=t,count=COUNT,
                             correct=int(counts[t-1]),accuracy=float(counts[t-1]/COUNT),
                             gained_from_n=int((correct[t-1]&~correct[n-1]).sum()),
                             lost_from_n=int((~correct[t-1]&correct[n-1]).sum())))
            if SPLIT=="length-recheck":
                rows[-1].update(mode_at_n=int(choices.argmax()),mode_count_at_n=int(choices.max()),
                                distinct_at_n=int(np.count_nonzero(choices)),
                                unique_inputs=len(np.unique(x,axis=0)) if t==n else "")
    check(offset==len(lines),case)
    return rows


def worker(case,band):
    run = read(out/"run.json")
    check(snapshot()==run["source"],"source mismatch")
    cp,sha = checkpoint(case)
    ns = lengths(case, band)
    target = out/band/case
    tmp = out/band/(case+".inprogress")
    check(not target.exists() and not tmp.exists(),case)
    print(now(),case,band,sha,os.environ["CUDA_VISIBLE_DEVICES"],flush=True)
    measure.evaluate(case,cp,tmp,torch.device("cuda"),split=SPLIT,lengths=ns,
                     count=COUNT,chunk=CHUNK)
    validate(tmp,case,ns,sha,run["questions"])
    tmp.rename(target)
    print(now(),case,band,"verified",flush=True)


def available():
    done = set()
    for root in (first,second):
        q = read(root/"queue.json")
        check(not q["failed"] and q["phase"] not in ("failed","paused"),str(q["failed"]))
        done.update(q["finished"])
    check(done<=set(ORDER),"unexpected case")
    return done


def preflight():
    check(sorted(ORDER)==sorted(protocol.ALL) and len(ORDER)==45,"case list")
    check(not set(read(first/"run.json")["order"])&set(read(second/"run.json")["order"]),"overlap")
    check(sorted(read(first/"run.json")["order"]+read(second/"run.json")["order"])==sorted(ORDER),"training order")
    check(not (out/"run.json").exists(),"already prepared")
    ready = available()
    questions = question_hashes()
    hashes = {case:checkpoint(case)[1] for case in sorted(ready)}
    for case in ("F1-17","F2-17","P1-17","K1-17"):
        cp,sha = checkpoint(case)
        path = out/"smoke"/case
        probe = 14 if SPLIT=="length-recheck" else 12
        measure.evaluate(case,cp,path,torch.device("cpu"),split=SPLIT,
                         lengths=[probe],count=COUNT,chunk=CHUNK)
        rows = validate(path,case,[probe],sha,questions)
        print("CPU check",case,probe,[r["correct"] for r in rows if r["t"]==probe],flush=True)
    record(out/"run.json",source=snapshot(),questions=questions,first=str(first),second=str(second),
           initial=hashes,count=COUNT,stream=STREAM,chunk=CHUNK,bands=BANDS,order=ORDER,
           split=SPLIT, lengths={c:list(lengths(c,"recheck")) for c in ORDER}
           if SPLIT=="length-recheck" else None,concurrency=LIMIT,poll=POLL)
    print("verified",len(hashes),"ready checkpoints and",len(questions),"test sets",flush=True)


def write_summary(done):
    tmp = out/"summary.tmp"
    with tmp.open("w",newline="") as f:
        writer = None
        for key in sorted(done):
            for row in done[key]:
                if writer is None:
                    writer = csv.DictWriter(f,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
    tmp.replace(out/"summary.csv")


def dispatch():
    check("CUDA_VISIBLE_DEVICES" not in os.environ,"existing GPU allocation")
    lock = (out/"dispatch.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run = read(out/"run.json")
    check((run["split"],run["count"],run["stream"])==(SPLIT,COUNT,STREAM),"wrong queue")
    check(run["source"]==snapshot() and run["questions"]==question_hashes(),"preflight mismatch")
    order = [(band,case) for band in BANDS for case in ORDER]
    active,done,failed = {},{},{}
    previous = set()
    def collect(key):
        band,case = key
        path = out/band/case
        cp,sha = checkpoint(case)
        done[key] = validate(path,case,lengths(case,band),sha,run["questions"])
    for key in order:
        if (out/key[0]/key[1]).exists():
            collect(key)
    write_summary(done)
    while True:
        for key,(proc,lease,uuid,gpu) in list(active.items()):
            if proc.poll() is None:
                continue
            lease.close()
            del active[key]
            try:
                check(proc.returncode==0,(key,proc.returncode))
                collect(key)
                write_summary(done)
                print(now(),"verified",key,flush=True)
            except Exception as exc:
                traceback.print_exc()
                failed[str(key)] = repr(exc)
        try:
            ready = available()
        except Exception as exc:
            failed["training"] = repr(exc)
            ready = set()
        pending = [k for k in order if k[1] in ready and k not in done and k not in active]
        paused = (out/"STOP").exists()
        free = {}
        # Give the existing 8190 queue priority, including its still-pending weights.
        defer = False
        if SPLIT=="length-recheck":
            older = read(out.parent/"length-8190"/"queue.json")
            defer = bool(older.get("active") or older["pending"])
        if pending and not failed and not paused and not defer and len(active)<LIMIT:
            try:
                free = idle()
                for uuid,gpu in sorted(free.items(),key=lambda pair:pair[1]):
                    if not pending or len(active)>=LIMIT or (out/"STOP").exists():
                        break
                    if uuid not in previous or any(v[2]==uuid for v in active.values()):
                        continue
                    lease = (second.parent/f"p019-{uuid}.lock").open("a")
                    try:
                        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        lease.close()
                        continue
                    if uuid not in idle():
                        lease.close()
                        continue
                    key = pending.pop(0)
                    band,case = key
                    env = dict(os.environ,CUDA_VISIBLE_DEVICES=uuid)
                    with (out/f"{case}-{band}.log").open("a") as log:
                        flags = ["--recheck"] if SPLIT=="length-recheck" else []
                        proc = subprocess.Popen([sys.executable,"-u",str(SCRIPT),*flags,"worker",
                            str(out),case,band],env=env,stdout=log,stderr=subprocess.STDOUT,
                            pass_fds=(lease.fileno(),))
                    active[key] = proc,lease,uuid,gpu
                    print(now(),"start",case,band,gpu,proc.pid,flush=True)
            except (subprocess.SubprocessError,OSError,ValueError) as exc:
                print(now(),"poll error",repr(exc),flush=True)
                free = {}
        previous = set(free)
        phase = ("completed" if len(done)==len(order) else "failed" if failed else "paused" if paused
                 else "running" if active else "waiting_previous" if pending and defer
                 else "waiting_gpu" if pending else "waiting_training")
        record(out/"queue.json",phase=phase,training_ready=len(ready),failed=failed,
               active=[dict(band=k[0],case=k[1],gpu=v[3],pid=v[0].pid) for k,v in active.items()],
               pending=pending,finished=list(done),waiting_training=[c for c in ORDER if c not in ready])
        if not active and phase in ("completed","failed","paused"):
            print(now(),phase,failed,flush=True)
            if phase=="completed":
                record(out/"done.json",summary=base.digest(out/"summary.csv"),jobs=len(done))
            return int(bool(failed))
        time.sleep(POLL)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recheck",action="store_true",help="independent 1024-question length evaluation")
    parser.add_argument("action",choices=["preflight","dispatch","worker"])
    parser.add_argument("out",type=Path)
    parser.add_argument("case",nargs="?",choices=ORDER)
    parser.add_argument("band",nargs="?",choices=(*BANDS,"recheck"))
    args = parser.parse_args()
    out = args.out.resolve()
    if args.recheck:
        COUNT, STREAM, LIMIT = measure.RECHECK_COUNT, measure.RECHECK_STREAM, 1
        SPLIT, BANDS = "length-recheck", {"recheck":measure.recheck_lengths(24)}
    if args.action=="worker" and (args.case is None or args.band not in BANDS):
        parser.error("Worker needs a case and a matching band")
    first = out.parent.parent/"plan019-711d688/batch1"
    second = out.parent/"batch39"
    if args.action=="preflight":
        preflight()
    elif args.action=="worker":
        worker(args.case,args.band)
    else:
        sys.exit(dispatch())
