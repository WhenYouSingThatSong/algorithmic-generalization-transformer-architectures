"""FSC frozen replay. Run from repo root. No fitting, stage beside fresh output."""
import csv, gzip, json, random, sys
from pathlib import Path

import torch
sys.path.insert(0,str(Path.cwd()/"PLAN-012"))
from beyond_tasks.eq_edit import Write

ARMS=("normal","hold")
OUT=Path(__file__).resolve().parent
BASE=Path("tmp/plan017-exp120-fsc-v1")
OLD=BASE/"results"


def pairs(records, seed, n):
    # Common donor identity across both models, different examples, matched length.
    def good(r):
        return all(r["pred"][m][0]==r["y"] for m in ARMS)
    pool=[i for i,r in enumerate(records) if good(r)]
    rng=random.Random(f"eq-replay/{seed}/{n}")
    sites=[]
    for i in pool:
        same=[j for j in pool if records[j]["y"]==records[i]["y"]
              and records[j]["tokens"]!=records[i]["tokens"]]
        diff=[j for j in pool if records[j]["y"]!=records[i]["y"]]
        if same and diff:
            sites.append((i,rng.choice(same),rng.choice(diff)))
    return sites


def movement(h):
    norm=h.norm(dim=-1).clamp_min(1e-8)
    def shift(k):
        return ((h[:,k:]-h[:,:-k]).norm(dim=-1)/norm[:,:-k]).mean(1)
    return torch.stack([shift(k) for k in (1,2,4)],1)


def run(model,x,donors=None):
    size,n=x.shape
    hs=[]
    for i in range(0,size,32):
        part=x[i:i+32]
        rows=torch.arange(len(part),device=x.device)
        lens=torch.full_like(rows,n)
        edit={} if donors is None else {n:Write(rows,lens,donors[i:i+32])}
        _,states=model(part,lens,rounds=n+4,return_eq=True,intervention=edit)
        # Hook writes after snapshots, so state at n here is still pre-swap.
        hs.append(states[n-1:].transpose(0,1).contiguous())
    h=torch.cat(hs)
    if donors is not None:
        h[:,0]=donors
    if not torch.isfinite(h).all():
        raise ValueError("nonfinite state")
    return h,torch.cat([model.readout(a).argmax(-1) for a in h.split(32)])


def evaluate(model,records,seed,n,arm,device,summary,trace):
    pred=torch.tensor([r["pred"][arm] for r in records],device=device)
    x=torch.tensor([r["tokens"] for r in records],device=device)
    y=torch.tensor([r["y"] for r in records],device=device)
    assert len(x)==512 and x.shape[1]==n
    h,base=run(model,x)
    assert torch.equal(base,pred)
    common=torch.tensor([[r["pred"][m] for m in ARMS] for r in records],device=device)
    ok=common==y[:,None,None]
    both=ok[:,:,0].all(1)
    stable=ok.all((1,2))
    samewrong=(common[:,0,0]==common[:,1,0]) & ~both & (common[:,0,0]<16)
    fixedwrong=samewrong & (common==common[:,:,:1]).all((1,2))
    masks=dict(all=torch.ones_like(both),both=both,stable=stable,
               samewrong=samewrong,fixedwrong=fixedwrong)
    stats=movement(h)
    for group,mask in masks.items():
        v=stats[mask]
        summary.writerow([seed,n,arm,group,len(v)]+
                         (v.quantile(0.5,dim=0).tolist() if len(v) else [""]*3)+[""]*5)
    if arm not in ARMS:
        return
    sites=pairs(records,seed,n)
    if not sites:
        return
    ix,s,d=torch.tensor(sites,device=device).T
    for mode,donor in (("self",ix),("same",s),("other",d)):
        repl=h[:,0].clone()
        repl[ix]=h[donor,0]
        edited,z=run(model,x,repl)
        assert torch.equal(z[:,0],torch.cat([model.readout(a).argmax(-1) for a in repl.split(32)]))
        assert torch.equal(z[ix,0],y[donor])
        assert (z[ix,0]!=y[ix]).eq(mode=="other").all()
        if mode=="self":
            assert torch.equal(z,base) and torch.equal(edited,h)
        response=z[ix]==y[ix,None]
        for label,keep in (("eligible",both[ix]),("stable_eligible",stable[ix])):
            q=response[keep]
            summary.writerow([seed,n,arm,label+"_"+mode,len(q),*[""]*3,
                              int(q[:,1].sum()),int(q[:,-1].sum()),
                              int(q[:,-2:].all(1).sum()),int(q[:,1:].all(1).sum()),
                              int((z[ix,-1]==y[donor])[keep].sum())])
        for row in torch.cat([ix[:,None],donor[:,None],stable[ix,None].long(),y[ix,None],
                              z[ix]],1).cpu().tolist():
            trace.writerow([seed,n,arm,mode]+row)


@torch.inference_mode()
def main():
    sys.path.insert(0,str(BASE.resolve()))
    import pilot as p
    info=json.loads((OLD/"done.json").read_text())
    assert torch.cuda.device_count()==1 and p.sha(Path(p.__file__))==info["script"]
    assert p.sha(OLD/"summary.csv")==info["summary"]
    assert info["torch"]==torch.__version__ and info["precision"]==torch.get_float32_matmul_precision()
    with (OUT/"summary.csv").open("x",newline="") as f,gzip.open(OUT/"trace.csv.gz","xt",newline="") as z:
        summary=csv.writer(f,lineterminator="\n")
        summary.writerow("seed,n,arm,group,count,step1,step2,step4,next,end,last2,all4,donor_end".split(","))
        trace=csv.writer(z)
        trace.writerow("seed,n,arm,mode,i,donor,stable,y,edit,p1,p2,p3,p4".split(","))
        for seed in (17,18,19):
            bank={k:[] for k in (12,32,36)}
            with gzip.open(OLD/f"{seed}-paired.jsonl.gz","rt") as raw:
                for line in raw:
                    r=json.loads(line)
                    if r["n"] in bank:
                        group=bank[r["n"]]
                        assert r["i"]==len(group) and r["seed"]==seed
                        group.append(r)
            model=p.load(seed,Path("tmp/runs/plan012-runs")).eval().cuda()
            for arm in ("initial",*ARMS):
                if arm!="initial":
                    path=OLD/f"{seed}-{arm}.pt"
                    rec,=[r for r in info["runs"] if (r["seed"],r["arm"])==(seed,arm)]
                    assert p.sha(path)==rec["weights"]
                    data=torch.load(path,map_location="cpu",weights_only=True)
                    assert (data["seed"],data["arm"],data["source"],data["steps"])==(seed,arm,p.HASHES[seed],1000)
                    model.load_state_dict(data["model"])
                for n,rows in bank.items():
                    evaluate(model,rows,seed,n,arm,"cuda",summary,trace)
                print("verified",seed,arm,flush=True)
                f.flush()
    (OUT/"verified.json").write_text(json.dumps({s:p.sha(OUT/s) for s in
                    ("summary.csv","trace.csv.gz","replay.py")},indent=2))
    print("PASS")


if __name__=="__main__":
    main()
