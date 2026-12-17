"""Frozen matched old-answer tests. Use audit.py from 103 on PYTHONPATH."""
from audit import *
from collections import Counter
from multiprocessing import get_context
import csv
HERE=Path(__file__).resolve().parent
torch.set_float32_matmul_precision("highest")

def candidate(e,t):
    if t<2 or (t>=e.depth and t-e.depth not in (0,5,50)):return []
    now=e.distance[min(t,e.depth)].astype(int)
    nxt=e.distance[min(t+1,e.depth)].astype(int)
    prev=e.distance[min(t-1,e.depth)]
    phase='advance' if t<e.depth else f"H+{t-e.depth}"
    found={}
    for v,d in enumerate(now):
        if v==e.source or d<0:continue
        ok=e.neighbors[v]>=0
        u=e.neighbors[v,ok]
        w=e.weights[v,ok].astype(int)
        assert v not in u
        m=np.where(now[u]>=0,now[u]+w,10000)
        assert m.min()==nxt[v]
        jump=d-nxt[v]
        assert jump>=0
        if jump>0:
            kind="accept1" if jump==1 else "acceptMore"
            if kind not in found:found[kind]=(v,-1)
        else:
            donors=u[(m==d)&(now[u]>e.base+1)&(u!=e.source)]
            if len(donors) and "reject1" not in found:
                donor=int(donors[0])
                assert (m-(u==donor)).min()==d-1
                found["reject1"]=(v,donor)
                found["unchanged"]=(v,-1)
        if len(found)==4:break
    for kind,(v,donor) in found.items():
        inc=e.neighbors[v]
        inc=inc[inc>=0]
        yield phase,kind,v,donor,int(now[v]),int(nxt[v]),bool(prev[v]==now[v] and np.array_equal(prev[inc],now[inc]))

def number(o):
    return torch.where(o.reach_logit>=0,o.distance_logits.argmax(-1),-1)

def measure(es,states,history,prev,models,t,tab):
    cases=defaultdict(list)
    for i,e in enumerate(es):
        for p,k,v,u,d,z,same in candidate(e,t):
            cases[k].append((i,p,v,u,d,z,same))
    for k,items in cases.items():
        index,ph,v,u,d,z,steady=zip(*items)
        batch=collate([es[i] for i in index])
        b=batch.inputs
        lbl,valid,_=batch.target(t)
        ix=torch.tensor(index)
        v,u,d,z=map(torch.tensor,(v,u,d,z))
        rows=torch.arange(len(ix))
        if k=='reject1':
            lbl=lbl.clone()
            assert valid[rows,u].all() and not b.source[rows,u].any()
            lbl[rows,u]-=1
        target=torch.zeros_like(b.valid)
        target[rows,v]=True
        neighbors=torch.zeros_like(target)
        r,slot=b.edge_mask[rows,v].nonzero(as_tuple=True)
        neighbors[r,b.neighbors[r,v[r],slot]]=True
        assert not (neighbors&target).any()
        common=(prev[0][ix,v]==d)&(prev[1][ix,v]==d)
        two=common & torch.tensor(steady)
        outputs=[]
        for ia,m in enumerate(models):
            n=lbl.shape[1]
            h=states[ia][2][ix,:n]
            h0=history[ia][ix,:n]
            fields=m.fields_from_distance(lbl,valid)
            layout=m._layout(b)
            pred=[]
            for mask in (None,target,neighbors,target|neighbors):
                alt=h if mask is None else torch.where(mask[...,None],h0,h)
                o=m._step(b,(fields,valid.float(),alt),layout)
                assert torch.isfinite(o.distance_logits).all() and torch.isfinite(o.reach_logit).all()
                pred.append(number(o)[rows,v])
            outputs.append(torch.stack(pred))
        for g,phase in enumerate(ph):
            for part,enabled in (("all",True),("common",common[g]),("stable_history",two[g])):
                if not enabled:continue
                for j,mode in enumerate(("intact","self","in","both")):
                    for a,pred in zip("CD",outputs):
                        q=int(pred[j,g]);base=int(pred[0,g])
                        good=q==int(z[g]);anchor=base==int(z[g])
                        tab[phase,k,part,mode,a].update(n=1,correct=int(good),old=int(q==int(d[g])),
                            missed=int(q<0),lost=int(anchor and not good),saved=int(not anchor and good))

@torch.inference_mode()
def run(job):
    sd,sp,smoke=job
    data=CachedGraphs(ROOT/"plan014-stage1-wide-cache",sp,wide=True)
    ref=json.loads((ROOT/"plan014-frozen-h100-v1/spec.json").read_text())
    assert data.meta["payload_sha256"]==ref["payloads"][sp] and len(data)==500
    models=[]
    for a in "CD":
        m,dig=load(sd,a)
        assert dig==ref["pins"][f"{a}-{sd}"]["weight"]
        models.append(m)
    assert torch.equal(models[0].distance_codebook,models[1].distance_codebook)
    tab=defaultdict(Counter)
    start=time.time()
    for i in range(0,500,32):
        es=[data[j] for j in range(i,min(i+32,500))]
        x=collate(es).inputs
        layout=models[0]._layout(x)
        states=[m.initial_state(x) for m in models]
        times=set([t for e in es for t in (e.depth,e.depth+5,e.depth+50)])
        for t in range(1,max(times)+1):
            history=[s[2] for s in states]
            out=[m._step(x,s,layout) for m,s in zip(models,states)]
            states=[o.state for o in out]
            if t>=2 and (t<max(e.depth for e in es) or t in times):
                assert all(torch.isfinite(s[2]).all() for s in states)
                measure(es,states,history,[number(o) for o in out],models,t,tab)
        if smoke:break
    for (phase,k,part,mode,a),r in tab.items():
        base=tab[phase,k,part,"intact",a]
        assert r["n"]==base["n"]==tab[phase,k,part,mode,"D"]["n"]
        assert r["correct"]-base["correct"]==r["saved"]-r["lost"]
        if k in ("reject1","unchanged"):assert r["correct"]==r["old"]
        else:assert r["correct"]+r["old"]<=r["n"]
        if k=="reject1":assert r["n"]==tab[phase,"unchanged",part,mode,a]["n"]
    rec=[dict(seed=sd,split=sp,phase=p,role=k,part=g,mode=i,arm=a,**r) for (p,k,g,i,a),r in sorted(tab.items())]
    if not smoke:
        with (HERE/f"roles-{sp}-{sd}.csv").open("x",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rec[0]),lineterminator="\n")
            w.writeheader();w.writerows(rec)
    print(sd,sp,len(tab),round(time.time()-start,1),flush=True)

if __name__=="__main__":
    if sys.argv[1]=="check":
        for sp in ("sparse","depth20"):run((42,sp,True))
    elif sys.argv[1]=="full":
        with get_context("fork").Pool(4) as pool:
            pool.map(run,[(sd,sp,False) for sp in ("sparse","depth20") for sd in SEEDS])
