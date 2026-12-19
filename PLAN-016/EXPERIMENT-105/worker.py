"""Hold-length ablation for PLAN-016. From the repo root, build.py first."""
import sys, time, json, math, os, random
from collections import Counter
from pathlib import Path
from dataclasses import asdict

from build import PIN, P, HERE, sha
sys.path.insert(1,str(P.resolve()))
import torch
import numpy as np
import fit105 as tr
from policy105 import Policy, START
from stage1_data import CachedGraphs, collate, WIDE_CACHE
from stage1_model import LoopModel, ModelConfig
from stage2_transfer import Policy as OldPolicy

torch.set_float32_matmul_precision("high")
CFG = ModelConfig("C","scalar_fourier",2,distance_head_type="classification")
SEEDS = (42,1234,7,2024,2025,2026,7777)
REF = P/"stage1-smoke/wide-codebook/cache-audit.json"
REFDATA = json.loads(REF.read_text())["splits"]

def check(b, msg):
    if not b:
        raise ValueError(msg)

def write(path, obj):
    with path.open("x") as f:
        json.dump(obj,f,allow_nan=False,indent=2)

def data(split):
    ds=CachedGraphs(WIDE_CACHE,split,wide=True)
    check(ds.meta["payload_sha256"]==REFDATA[split]["payload_sha256"] and
          len(ds)==REFDATA[split]["graphs"],split)
    return ds

def manifest():
    for name,v in PIN.items():
        check(sha(P/(name+".py"))==v,name)
    old=json.loads(Path("tmp/plan014-s2-d01/check.json").read_text())
    check(sha(REF)==old["cache_audit"],"cache identity")
    return dict(code={f.name:sha(f) for f in sorted(HERE.glob("*.py"))},
        base=PIN,cache=sha(REF),torch=str(torch.__version__),precision=torch.get_float32_matmul_precision(),
        seeds=list(SEEDS),arms=["C","D"],hold=["none","long"],epochs=10,steps=6250,batch=32,
        tf=1563,first=START,selection="last.pt",config=asdict(CFG))

def smoke(device):
    train=data("train")
    check(len(train)==20000 and len(data("val_id"))==1000,"graph count")
    b=collate([train[i] for i in range(32)])
    check(b.depth.min()<b.depth.max()==8,"mixed batch")
    for seed in SEEDS:
        for hold,slack in (("none",0),("long",20)):
            d=Policy(seed,"D",hold)
            check(d.prepare(b,START-1,slack) is None and
                  Policy(seed,"C",hold).prepare(b,START,slack) is None,"protocol")
            totals=Counter()
            for step in range(START,START+16):
                groups=d.prepare(b,step,slack).groups
                if hold=="long":
                    check(groups==OldPolicy(seed).prepare(b,step,slack).groups,"long policy")
                seen=set()
                for t,group in groups.items():
                    for i,g,site in group:
                        check(g not in seen and g==int(b.seeds[i]),"duplicate")
                        seen.add(g)
                        check(t < (int(b.depth[i]) if hold=="none" else 28),"boundary")
                        check((t<int(b.depth[i]))==(site.phase=="active"),"phase")
                        check(int(b.distance[t if t<8 else 8,i,site.donor]-b.distance[min(8,t),i,site.target])==site.delta,"delta")
                        totals[site.phase]+=1
            check(totals["active"] and bool(totals["stable"])==(hold=="long"),totals)
    torch.manual_seed(42)
    model=LoopModel(CFG).to(device)
    opt,sched=tr.optimizer_for(model,.001,6250)
    bb=b.to(device)
    original=tr.round_loss
    for hold,slack in [("none",0),("long",20)]:
        recorded=[]
        def inspect(out,inputs,target):
            t=len(recorded)+1
            intended=bb.inputs.valid if slack else bb.inputs.valid & (bb.depth[:,None]>=t)
            check(torch.equal(inputs.valid,intended),"mask")
            recorded.append((out,intended))
            return original(out,inputs,target)
        tr.round_loss=inspect
        diagnostics={}
        def gradients(model, optimizer):
            for out,mask in recorded:
                for x in (out.distance_logits,out.reach_logit,out.pred_prob):
                    check(x.grad is not None and (x.grad[~mask]==0).all(),"masked gradient")
        def inspect_grad(out,inputs,target):
            for x in (out.distance_logits,out.reach_logit,out.pred_prob):
                x.retain_grad()
            return inspect(out,inputs,target)
        tr.round_loss=inspect_grad
        try:
            loss,norm=tr.train_update(model,bb,opt,sched,slack,transfers=Policy(42,"D",hold).prepare(b,START,slack),
                          diagnostics=diagnostics,before_clip=gradients)
            check(len(recorded)==8+slack and diagnostics["transfers"] and math.isfinite(loss),"update")
            print(device,hold,len(recorded),loss,norm,flush=True)
        finally:
            tr.round_loss=original
        recorded.clear()
    if device=="cuda":
        print("peak MiB",torch.cuda.max_memory_allocated()//2**20,flush=True)
    print("PASS policy and gradient checks",flush=True)

def audit(out,arm,hold,seed):
    ck=torch.load(out/"last.pt",weights_only=True,map_location="cpu")
    check(ck["config"]==asdict(CFG) and ck["seed"]==seed and ck["epoch"]==10 and
          ck["scheduler"]["last_epoch"]==6250 and ck["optimizer"]["state"] and
          ck["selection"]==["last.pt"] and ck["splits_opened"]==["train","val_id"] and
          ck["intervention"]==Policy(seed,arm,hold).settings and not (out/"best_id.pt").exists(),"checkpoint")
    totals=Counter()
    rng=random.Random(seed)
    with (out/"steps.jsonl").open() as f:
        for step,line in enumerate(f,1):
            r=json.loads(line)
            slack=0 if hold=="none" else rng.randint(10,20)
            check(r["step"]==step and len(r["H"])==32 and 5<=min(r["H"])<=max(r["H"])<=8 and
                  r["slack"]==slack and r["graph_rounds"]==32*(max(r["H"])+slack-1) and
                  r["teacher_probability"]==tr.teacher_probability(step,1563) and
                  math.isfinite(r["loss"]) and math.isfinite(r["preclip_norm"]),step)
            if arm=="D" and step>=START:
                events=r["transfers"]
                check(len(events)==len({e["graph"] for e in events})<=r["eligible_graphs"]<=32,step)
                totals["eligible"]+=r["eligible_graphs"]
                for e in events:
                    check(abs(e["delta"]) in (1,2,5) and e["target"]!=e["donor"] and
                          (hold=="long" or e["phase"]=="active") and 1<=e["t"]<max(r["H"])+slack,step)
                    totals[e["phase"]]+=1
                    totals["changed"]+=int(e["changed"])
            else:
                check("transfers" not in r,"unexpected transfer")
    check(step==6250 and (arm=="C" or (totals["active"] and bool(totals["stable"])==(hold=="long"))),"dose")
    return dict(events=dict(totals),val=ck["val_id"],hashes={n:sha(out/n) for n in
            ("steps.jsonl","training.jsonl","warmup.pt","last.pt")})

def run(arm,hold,seed):
    check(arm in ("C","D") and hold in ("none","long") and seed in SEEDS,"config")
    check(json.loads((HERE/"spec.json").read_text())==manifest(),"code drift")
    data("train")
    data("val_id")
    out=HERE/"runs"/f"{arm}-{hold}-{seed}"
    out.mkdir(parents=True,exist_ok=False)
    start=time.time()
    tr.fit(WIDE_CACHE,out,CFG,seed,10,32,.001,"cuda",teacher_forcing_steps=1563,policy=Policy(seed,arm,hold))
    summary=audit(out,arm,hold,seed)
    write(out/"trained.json",dict(arm=arm,hold=hold,seed=seed,elapsed=time.time()-start,
        peak=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name(),**summary))

if __name__=="__main__":
    if sys.argv[1]=="check":
        smoke("cpu")
        write(HERE/"spec.json",manifest())
    elif sys.argv[1]=="pilot":
        smoke("cuda")
    elif sys.argv[1]=="train":
        run(sys.argv[2],sys.argv[3],int(sys.argv[4]))
