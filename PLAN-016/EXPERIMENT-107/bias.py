"""No parameter updates. Run at server repo root with audit.py from EXPERIMENT-103."""
from audit import *
from frozen_long_trace import decisions,finite
import csv
OUT=Path(__file__).resolve().parent
HIST=ROOT/"plan014-frozen-h100-v1"
torch.set_float32_matmul_precision("high")

def reference(arm,seed,split,digest):
    folder=HIST/"cases"/f"{arm}-{seed}-{split}"
    rec=json.loads((folder/"done.json").read_text())
    assert json.loads((HIST/"spec.json").read_text())["pins"][f"{arm}-{seed}"]["weight"]==digest and sha(folder/"FR.npz")==rec["files"]["FR.npz"]
    return np.load(folder/"FR.npz")

def batches(split):
    data=CachedGraphs(ROOT/"plan014-stage1-wide-cache",split,wide=True)
    assert data.meta["payload_sha256"]==json.loads((HIST/"spec.json").read_text())["payloads"][split]
    assert len(data)==500
    for i in range(0,500,32):
        es=[data[k] for k in range(i,min(i+32,500))]
        yield i,es,collate(es).to("cuda")

def select(states,depth):
    return tuple(torch.stack(ch)[depth-1,torch.arange(len(depth),device="cuda")] for ch in zip(*states))

def intact(es,rec,db,offset):
    arr=torch.stack(rec).cpu().numpy()
    for j,e in enumerate(es):
        ref=db[str(e.seed)]
        start=0 if not offset else e.depth
        n=e.depth if not offset else 100
        assert np.array_equal(arr[:n,j,:len(e.neighbors)],ref[start:start+n]),(e.seed,offset)

def save(path,rows):
    with open(OUT/path,"x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

@torch.no_grad()
def run(split,seed,arm,test):
    m,digest=load(seed,arm)
    m.cuda()
    versions=[p._version for p in m.parameters()]
    totals=defaultdict(lambda:np.zeros(7,dtype=np.int64))
    with reference(arm,seed,split,digest) as db:
        for i,es,b in batches(split):
            x=b.inputs
            layout=m._layout(x)
            valid=x.valid&~x.source
            y=b.distance[-1]
            assert b.reached[-1][valid].all()
            state=m.initial_state(x)
            states=[];rec=[]
            for _ in range(max(e.depth for e in es)):
                out=m._step(x,state,layout)
                state=out.state
                states.append(state)
                rec.append(decisions(out))
            intact(es,rec,db,False)
            h=select(states,b.depth)
            answers=select([(d,) for d in rec],b.depth)[0]
            right=(answers[:,:,0]==y)&answers[:,:,1].bool()&valid
            def label(o):
                return (o.reach_logit>=0)&(o.distance_logits.argmax(-1)==y)&valid
            standard=[]
            for branch in ["base","L1up","L1down","L2up","L2down"]:
                state=h
                hook=None
                if branch!="base":
                    layer=m.layers[int(branch[1])-1]
                    def change(mod,args,score):
                        z=score.clone()
                        z[0]+=math.log(2)*(1 if branch.endswith("up") else -1)
                        return z
                    hook=layer.edge_score.register_forward_hook(change)
                rec=[]; checks=[]; vals=[]; times=[]
                keep=right
                for k in range(1,101):
                    out=m._step(x,state,layout)
                    state=out.state
                    checks.append(finite(out))
                    good=label(out)
                    keep=keep&good
                    if branch=="base":
                        rec.append(decisions(out))
                        standard.append(good)
                    if k in (1,5,20,50,100):
                        times.append(k)
                        vals.append(torch.stack([v.sum() for v in (valid,right,good,keep,
                                        good&~standard[k-1],standard[k-1]&~good,good&right)]))
                if hook:hook.remove()
                if branch=="base":intact(es,rec,db,True)
                assert torch.stack(checks).all()
                for t,z in zip(times,torch.stack(vals).cpu().numpy()):
                    totals[branch,t]+=z
            if test: break
    assert versions==[p._version for p in m.parameters()]
    return [dict(split=split,seed=seed,arm=arm,branch=mode,step=t,**dict(zip(
        "n H right held helped hurt retained".split(),v))) for (mode,t),v in totals.items()]

if __name__=="__main__":
    split=sys.argv[1]; test="test" in sys.argv[2:]
    for seed in (SEEDS[:1] if test else SEEDS):
        for a in "CD":
            start=time.time()
            rows=run(split,seed,a,test)
            if not test: save(f"bias-{split}-{seed}-{a}.csv",rows)
            print(seed,a,round(time.time()-start,2),[x["right"] for x in rows if x["step"]==100],flush=True)
