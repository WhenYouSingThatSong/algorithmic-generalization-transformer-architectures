"""Paired architecture comparison for PLAN-016. From the repo root, build.py first."""
import sys, time, json, math, os, random
from collections import Counter
from pathlib import Path
from dataclasses import asdict

from build import PIN, P, HERE, sha
sys.path.insert(1,str(P.resolve()))
import torch
import numpy as np
import fit110 as tr
from stage2_transfer import START
from stage1_data import CachedGraphs, collate, WIDE_CACHE
from stage1_model import LoopModel, ModelConfig
from stage2_transfer import Policy as OldPolicy

torch.set_float32_matmul_precision("high")
CFG = ModelConfig("C","scalar_fourier",4,d_model=192,n_heads=8,distance_head_type="classification")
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
        seeds=list(SEEDS),arms=["C","D"],hold="short",epochs=10,steps=6250,batch=32,
        tf=1563,first=START,selection="last.pt",config=asdict(CFG))

class Policy(OldPolicy):
    def __init__(self,seed,arm):
        super().__init__(seed)
        self.arm=arm
        self.settings.update(arm=arm+"-cls",experiment="PLAN-016/110",probability=.25 if arm=="D" else 0)
    def prepare(self,batch,step,slack):
        if self.arm=="D":return super().prepare(batch,step,slack)

def smoke(device):
    train=data("train")
    check(len(train)==20000 and len(data("val_id"))==1000,"graphs")
    b=collate([train[i] for i in range(32)])
    check(b.depth.min()<b.depth.max()==8,"mixed")
    for seed in SEEDS:
        check(Policy(seed,"D").prepare(b,START-1,2) is None,"early D")
        check(Policy(seed,"C").prepare(b,START,6) is None,"clean")
        phases=set()
        for slot in range(16):
            t=START+slot
            slack=2+slot%5
            a=Policy(seed,"D").prepare(b,t,slack)
            check(a.groups==OldPolicy(seed).prepare(b,t,slack).groups,"policy")
            for k,v in a.groups.items():
                for i,g,s in v:
                    phases.add(s.phase)
                    check(1<=k<8+slack and g==int(b.seeds[i]) and
                      (k<int(b.depth[i]))==(s.phase=="active"),"site")
        check(phases=={"active","stable"},"phases")
    torch.manual_seed(42)
    model=LoopModel(CFG).to(device)
    check(len(model.layers)==4 and all(l.heads==8 and l.head_dim==24 for l in model.layers)
          and model.pred_k.out_features==model.pred_q.out_features==64 and
          sum(p.numel() for p in model.parameters())==2103057,"architecture")
    bb=b.to(device)
    state=model.initial_state(bb.inputs)
    o=model.step(bb.inputs,state)
    check(not any(a.requires_grad for a in o.state[:2]) and o.state[2].requires_grad
          and o.state[2].shape[-1]==192 and torch.isfinite(o.distance_logits).all(),"feedback")
    check(not o.pred_prob[~bb.inputs.edge_mask].any(),"edge mask")
    opt,sched=tr.optimizer_for(model,.001,6250)
    for arm,slack in [("C",2),("D",6)]:
        diag={}
        def gradients(m,opt):
            for l in [*m.layers,m.pred_q,m.pred_k,m.hidden_in]:
                check(any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max()>0 for p in l.parameters()),"gradient")
        loss,norm=tr.train_update(model,bb,opt,sched,slack,transfers=Policy(42,arm).prepare(b,START,slack),
                     diagnostics=diag,before_clip=gradients)
        check(bool(diag.get("transfers"))==(arm=="D") and math.isfinite(loss+norm),"update")
        print(device,arm,loss,norm,flush=True)
    print("PASS 110",device,flush=True)

def audit(out,arm,hold,seed):
    ck=torch.load(out/"last.pt",weights_only=True,map_location="cpu")
    check(ck["config"]==asdict(CFG) and ck["seed"]==seed and ck["epoch"]==10 and
          ck["scheduler"]["last_epoch"]==6250 and ck["optimizer"]["state"] and
          ck["selection"]==["last.pt"] and ck["splits_opened"]==["train","val_id"] and
          ck["intervention"]==Policy(seed,arm).settings and not (out/"best_id.pt").exists(),"checkpoint")
    totals=Counter()
    rng=random.Random(seed)
    with (out/"steps.jsonl").open() as f:
        for step,line in enumerate(f,1):
            r=json.loads(line)
            slack=rng.randint(2,6)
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
                          (e["phase"] in ("active","stable")) and 1<=e["t"]<max(r["H"])+slack,step)
                    totals[e["phase"]]+=1
                    totals["changed"]+=int(e["changed"])
            else:
                check("transfers" not in r,"unexpected transfer")
    check(step==6250 and (arm=="C" or (totals["active"] and totals["stable"])),"dose")
    return dict(events=dict(totals),val=ck["val_id"],hashes={n:sha(out/n) for n in
            ("steps.jsonl","training.jsonl","warmup.pt","last.pt")})

def run(arm,hold,seed):
    check(arm in ("C","D") and hold=="short" and seed in SEEDS,"config")
    check(json.loads((HERE/"spec.json").read_text())==manifest(),"code drift")
    data("train")
    data("val_id")
    out=HERE/"runs"/f"{arm}-{hold}-{seed}"
    out.mkdir(parents=True,exist_ok=False)
    start=time.time()
    tr.fit(WIDE_CACHE,out,CFG,seed,10,32,.001,"cuda",teacher_forcing_steps=1563,policy=Policy(seed,arm))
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
