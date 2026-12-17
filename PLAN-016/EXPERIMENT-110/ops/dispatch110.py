"""Single-device pinned queue. Launch from repository root exactly once."""
import csv, hashlib, json, os, subprocess, sys, time
from pathlib import Path
P=Path(__file__).resolve().parents[1]
DEVICE="GPU-fc258ddb-d2b2-7139-dd58-b91b689f68b9"
def log(*a):
    print(time.strftime("%F %T %z"),*a,flush=True)
def idle():
    def query(q):
        return subprocess.check_output(["nvidia-smi","-i","5","--query-"+q,"--format=csv,noheader,nounits"],text=True,timeout=20).strip()
    gpu,mem,util=query("gpu=uuid,memory.used,utilization.gpu").split(", ")
    assert gpu==DEVICE
    return int(mem)<512 and int(util)==0 and not query("compute-apps=pid")
def stage(tag,*args):
    ready=0
    while ready<2:
        if (P/"PAUSE").exists():raise SystemExit("paused")
        if idle():ready+=1
        else:
            ready=0
            log("waiting",tag)
        if ready<2:time.sleep(4 if ready else 60)
    if (P/"PAUSE").exists():raise SystemExit("paused")
    log("start",tag)
    with (P/(tag+".log")).open("x") as f:
        subprocess.run([sys.executable,"-B",*map(str,args)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=DEVICE),
                       stdout=f,stderr=subprocess.STDOUT,check=True)
    log("done",tag)
def pair(seed):
    folders=[P/"runs"/f"{a}-short-{seed}" for a in "CD"]
    for a,d in zip("CD",folders):
        t=json.loads((d/"trained.json").read_text())
        ev=json.loads((d/"evaluated.json").read_text())
        assert ev['checkpoint']==t['hashes']['last.pt'] and len(ev['results'])==3
        assert {x['split'] for x in ev['results']}=={'test_id','sparse','depth20'}
        assert all(hashlib.sha256((d/x['split']/'done.json').read_bytes()).hexdigest()==x['receipt'] for x in ev['results'])
        assert not (d/"best_id.pt").exists()
    prev=Path("tmp/plan014-s2-d01/runs")/f"seed-{seed}"/"steps.jsonl"
    def events(r):
        return [[z[k] for k in ("graph","t","target","donor","delta")] for z in r.get("transfers",[])]
    n=0
    with (folders[0]/"steps.jsonl").open() as c,(folders[1]/"steps.jsonl").open() as d,prev.open() as hist:
        for j,lines in enumerate(zip(c,d,hist,strict=True),1):
            x,y,z=map(json.loads,lines)
            assert all(x[k]==y[k] for k in ("ids","H","teacher_graph_rounds","slack","lr","step"))
            assert x['step']==j and y["slack"]==z["slack"] and events(y)==events(z) and not events(x)
            n+=len(events(y))
    assert j==6250 and n>0
    (P/f"pair-{seed}.json").open("x").write(json.dumps(dict(seed=seed,steps=j,sites=n,pass_pair=True)))
    log("paired",seed,j,n)
if __name__=="__main__":
    if not __debug__:raise RuntimeError("checks required")
    assert Path("PLAN-014").is_dir() and (P/"spec.json").exists()
    (P/"queue-start").open("x").write(str(os.getpid()))
    stage("pilot",P/"worker.py","pilot")
    assert "PASS 110 cuda" in (P/"pilot.log").read_text()
    for sd in (42,1234,7,2024,2025,2026,7777):
        for a in "CD":stage(f"train-{a}-{sd}",P/"worker.py","train",a,"short",sd)
        for a in "CD":stage(f"eval-{a}-{sd}",P/"ops/evaluate.py",a,"short",sd)
        pair(sd)
    log("FINISHED")
