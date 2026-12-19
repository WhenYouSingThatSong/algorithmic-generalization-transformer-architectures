"""CPU replica of replay.py. Local script and pilot are read-only. Run from repo root."""
import csv, gzip, json, os, sys
from pathlib import Path
import torch
import replay as r

OUT=Path(__file__).resolve().parent
OLD=r.OLD
sys.path.insert(0,str(r.BASE.resolve()))
import pilot as p


class Save:
    def apply(self, state, active, readout):
        self.s=state
        return state


def clean(model, x):
    n=x.shape[1]
    all_eq, full=[],[]
    for q in x.split(32):
        save=Save()
        lens=torch.full((len(q),),n)
        _,hs=model(q,lens,rounds=n+4,return_eq=True,intervention={n:save})
        all_eq.append(hs[n-1:].transpose(0,1).contiguous())
        full.append(save.s)
    h=torch.cat(all_eq)
    assert h.isfinite().all()
    return h,torch.cat([model.readout(a).argmax(-1) for a in all_eq]),torch.cat(full)


def tail(model,x,h,full,donors):
    if donors is None:
        return h,torch.cat([model.readout(a).argmax(-1) for a in h.split(32)])
    chunks=[]
    for batch,q in enumerate(x.split(32)):
        i=batch*32
        lens=torch.full((len(q),),q.shape[1])
        emb=model.embedding(torch.nn.functional.pad(q,(0,1),value=model.eq))
        put=r.Write(torch.arange(len(q)),lens,donors[i:i+len(q)])
        state=put.apply(full[i:i+len(q)],lens,model.readout)
        assert torch.equal(state[:,-1],donors[i:i+len(q)])
        frames=[state[:,-1]]
        for _ in range(4):
            z=state+emb
            for block in model.blocks:
                z=block(z,None)
            state=model.final_norm(z)
            frames.append(state[:,-1])
        chunks.append(torch.stack(frames,1))
    result=torch.cat(chunks)
    assert result.isfinite().all()
    return result,torch.cat([model.readout(a).argmax(-1) for a in chunks])


def weights(seed,meta):
    for arm in ("initial",*r.ARMS):
        model=p.load(seed,Path("tmp/runs/plan012-runs")).eval()
        if arm!="initial":
            path=OLD/f"{seed}-{arm}.pt"
            rec,=[t for t in meta["runs"] if (t["seed"],t["arm"])==(seed,arm)]
            assert p.sha(path)==rec["weights"]
            data=torch.load(path,map_location="cpu",weights_only=True)
            assert (data["seed"],data["arm"],data["source"],data["steps"])==(seed,arm,p.HASHES[seed],1000)
            model.load_state_dict(data["model"])
        yield arm,model


@torch.inference_mode()
def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and __debug__
    meta=json.loads((OLD/"done.json").read_text())
    assert p.sha(Path(p.__file__))==meta["script"] and p.sha(OLD/"summary.csv")==meta["summary"]
    assert meta["torch"]==torch.__version__ and meta["precision"]==torch.get_float32_matmul_precision()
    print(torch.__version__,"threads",torch.get_num_threads(),flush=True)
    with (OUT/"summary.csv").open("x",newline="") as f,gzip.open(OUT/"trace.csv.gz","xt",newline="") as z,(OUT/"diff.csv").open("x",newline="") as d:
        summary=csv.writer(f,lineterminator="\n")
        summary.writerow("seed,n,arm,group,count,step1,step2,step4,next,end,last2,all4,donor_end".split(","))
        trace=csv.writer(z)
        trace.writerow("seed,n,arm,mode,i,donor,stable,y,edit,p1,p2,p3,p4".split(","))
        diff=csv.writer(d,lineterminator="\n")
        diff.writerow("seed,n,arm,i,offset,previous,current".split(","))
        for seed in (17,18,19):
            models=dict(weights(seed,meta))
            bank={k:[] for k in (12,32,36)}
            with gzip.open(OLD/f"{seed}-paired.jsonl.gz","rt") as raw:
                for line in raw:
                    row=json.loads(line)
                    if row["n"] in bank:
                        group=bank[row["n"]]
                        assert row["i"]==len(group) and row["seed"]==seed
                        group.append(row)
            for n,rows in bank.items():
                x=torch.tensor([t["tokens"] for t in rows])
                assert x.shape==(512,n)
                saved={}
                diff_count=0
                for arm,model in models.items():
                    h,y,full=clean(model,x)
                    old=torch.tensor([t["pred"][arm] for t in rows])
                    mismatches=(old!=y).nonzero().tolist()
                    diff_count+=len(mismatches)
                    for i,k in mismatches:
                        diff.writerow([seed,n,arm,i,k,int(old[i,k]),int(y[i,k])])
                    print(seed,n,arm,"mismatch",len(mismatches),flush=True)
                    saved[arm]=(h,full)
                d.flush()
                if diff_count:
                    raise ValueError("historical predictions differed, do not pool")
                for arm,model in models.items():
                    h,full=saved[arm]
                    def cached(m,q,donors=None):
                        assert m is model and torch.equal(q,x)
                        return tail(m,q,h,full,donors)
                    r.run=cached
                    r.evaluate(model,rows,seed,n,arm,"cpu",summary,trace)
                f.flush()
                print("verified",seed,n,flush=True)
    (OUT/"verified.json").write_text(json.dumps({s:p.sha(OUT/s) for s in
                    ("summary.csv","trace.csv.gz","diff.csv","cpu.py","replay.py")},indent=2))
    print("PASS")


if __name__=="__main__":
    main()
