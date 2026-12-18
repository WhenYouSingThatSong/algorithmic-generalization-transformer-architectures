"""Single-device paired queue. Requires manual release after audit."""
import csv, hashlib, json, os, subprocess, sys, time
from pathlib import Path
from release import require_release
ARMS = ("D2", "D3")
P=Path(__file__).resolve().parent
def log(*a):
    print(time.strftime("%F %T %z"),*a,flush=True)
def idle():
    def query(q):
        result = subprocess.check_output(["nvidia-smi","--query-"+q,"--format=csv,noheader,nounits"],text=True,timeout=20)
        return list(csv.reader(result.splitlines(),skipinitialspace=True))
    used = {r[0] for r in query("compute-apps=gpu_uuid")}
    return {int(i):uuid for i,uuid,mem,util in query("gpu=index,uuid,memory.used,utilization.gpu")
            if uuid not in used and int(mem)<512 and int(util)==0}
def stage(tag,*args):
    prev = {}
    while True:
        require_release(P)
        now = idle()
        free = [i for i in now if prev.get(i)==now[i]]
        if free:
            i = 5 if 5 in free else min(free)
            DEVICE = now[i]
            break
        prev = now
        if not now:log("waiting",tag)
        time.sleep(5 if now else 60)
    require_release(P)
    log("start",tag,i,DEVICE)
    with (P/(tag+".log")).open("x") as f:
        subprocess.run([sys.executable,"-B",*map(str,args)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=DEVICE),
                       stdout=f,stderr=subprocess.STDOUT,check=True)
    log("done",tag)
def pair(seed):
    folders=[P/"runs"/f"{a}-short-{seed}" for a in ARMS]
    for a,d in zip(ARMS,folders):
        t=json.loads((d/"trained.json").read_text())
        ev=json.loads((d/"evaluated.json").read_text())
        assert (t["arm"],t["seed"],t["hold"]) == (a,seed,"short")
        assert ev['checkpoint']==t['hashes']['last.pt'] and len(ev['results'])==3
        assert {x['split'] for x in ev['results']}=={'test_id','sparse','depth20'}
        assert all(hashlib.sha256((d/x['split']/'done.json').read_bytes()).hexdigest()==x['receipt'] for x in ev['results'])
        assert not (d/"best_id.pt").exists()
    prev=Path("tmp/plan014-s2-d01/runs")/f"seed-{seed}"/"steps.jsonl"
    def events(r):
        return [[z[k] for k in ("graph","t","target","donor","delta")] for z in r.get("transfers",[])]
    n=0
    with (folders[0]/"steps.jsonl").open() as d, (folders[1]/"steps.jsonl").open() as d3, prev.open() as hist:
        for j,lines in enumerate(zip(d,d3,hist,strict=True),1):
            y,x,z=map(json.loads,lines)
            assert all(x[k]==y[k] for k in ("ids","H","teacher_graph_rounds","slack","lr","step"))
            assert events(x)==events(y)
            assert [e["downstream_hold_by_round"] for e in x.get("transfers",[])] == [
                e["downstream_hold_by_round"] for e in y.get("transfers",[])]
            assert all(y[k]==z[k] for k in ("teacher_graph_rounds","slack","lr","step"))
            assert y['step']==j and y["slack"]==z["slack"] and events(y)==events(z)
            n+=len(events(y))
    assert j==6250 and n>0
    (P/f"pair-{seed}.json").open("x").write(json.dumps(dict(seed=seed,steps=j,sites=n,pass_pair=True)))
    log("paired",seed,j,n)
if __name__=="__main__":
    require_release(P)
    if not __debug__:raise RuntimeError("checks required")
    assert Path("PLAN-014").is_dir() and (P/"spec.json").exists()
    (P/"queue-start").open("x").write(str(os.getpid()))
    stage("pilot",P/"worker.py","pilot")
    assert "PASS 113 cuda" in (P/"pilot.log").read_text()
    for sd in (42,1234,7,2024,2025,2026,7777):
        for a in ARMS:stage(f"train-{a}-{sd}",P/"worker.py","train",a,"short",sd)
        for a in ARMS:stage(f"eval-{a}-{sd}",P/"evaluate.py",a,"short",sd)
        pair(sd)
    log("FINISHED")
