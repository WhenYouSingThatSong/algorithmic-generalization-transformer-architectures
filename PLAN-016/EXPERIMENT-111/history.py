"""CPU replay and hidden interventions on the exact experiment 109 candidates."""
from roles_v2 import candidate,number,load,SEEDS,CachedGraphs,ROOT,collate
from audit import sha
import torch,numpy as np,json,csv,sys,time
from pathlib import Path
from collections import defaultdict
from multiprocessing import get_context
P=Path(__file__).resolve().parent
REF=ROOT/"plan016-h109-v1"
assert __debug__ and sha(REF/"roles_v2.py")=="9a92e9443f3463030e85263f13b92543140b01c6ddd46b2c2a20a2f976b67cc5"
assert sha(ROOT/"plan016-grad-103/audit.py")=="a0e228b4f7b2ea85c7d73cde0c66e56d8dbbecbfc30049fa71ad25bfe69dcbc9"
assert sha(REF/"counts.csv")=="9ceb529e1bc5752da457b0890fba94379bb7f61abe0b158cad0fe82287d7093e"
MODES="base self one all self2 one2 all2 sizeS sizeU sameS sameU".split()

def features(e,t,k,v,u,d,z,stable):
    now=e.distance[min(t,e.depth)].astype(int)
    prev=e.distance[min(t-1,e.depth)]
    inc=e.neighbors[v]
    good=inc>=0
    inc=inc[good]
    w=e.weights[v,good]
    if u<0:
        val=d if k=="unchanged" else z
        ok=(now[inc]+w==val)&(now[inc]>=(e.base+1))&(inc!=e.source)
        if k=="unchanged":ok&=now[inc]>e.base+1
        u=int(inc[ok][0])
    assert v!=u and u!=e.source and now[u]>=0
    def donor(i):
        opts=np.flatnonzero(now==now[i])
        return next((int(j) for j in opts if j not in (v,u,e.source)),-1)
    changed=now!=prev
    assert stable==(not (changed[v] or changed[inc].any()))
    return (u,donor(v),donor(u),len(inc),int(changed[v]),int(changed[u]),int(changed[inc].sum()))

def measure(es,states,h1,h2,prev,models,t,tab,offset):
    cases=defaultdict(list)
    for i,e in enumerate(es):
        for p,k,v,u,d,z,same in candidate(e,t):
            if k=="acceptMore":continue
            cases[k].append((i,p,v,d,z,*features(e,t,k,v,u,d,z,same)))
    for k,items in cases.items():
        index,phase,v,d,z,u,ds,du,degree,sc,uc,ac=zip(*items)
        batch=collate([es[i] for i in index])
        b=batch.inputs
        lbl,valid,_=batch.target(t)
        ix,v,u,d,z,ds,du=map(torch.tensor,(index,v,u,d,z,ds,du))
        rows=torch.arange(len(ix))
        if k=='reject1':
            lbl=lbl.clone()
            assert valid[rows,u].all() and not b.source[rows,u].any()
            lbl[rows,u]-=1
        sm=torch.zeros_like(b.valid)
        sm[rows,v]=True
        um=torch.zeros_like(sm)
        um[rows,u]=True
        am=torch.zeros_like(sm)
        r,slot=b.edge_mask[rows,v].nonzero(as_tuple=True)
        am[r,b.neighbors[r,v[r],slot]]=True
        assert not (am&sm).any() and am[rows,u].all()
        assert am.sum(1).tolist()==list(degree)
        common=(prev[0][ix,v]==d)&(prev[1][ix,v]==d)
        pair=(ds>=0)&(du>=0)
        def add(name,x):
            tab[name].append(np.asarray(x))
        for name,x in dict(graph=ix+offset,t=[t]*len(ix),phase=phase,role=[k]*len(ix),v=v,u=u,d=d,z=z,
                          ds=ds,du=du,degree=degree,sc=sc,uc=uc,ac=ac,common=common,pair=pair).items():
            add(name,x)
        for a,m,s,last,earlier in zip("CD",models,states,h1,h2):
            n=lbl.shape[1]
            h=s[2][ix,:n]
            old=last[ix,:n]
            older=earlier[ix,:n]
            fields=m.fields_from_distance(lbl,valid)
            layout=m._layout(b)
            size=(old-h).norm(dim=-1)
            cap=torch.minimum(size[rows,v],size[rows,u])
            alpha=(cap[:,None]/size.clamp_min(1e-12)).clamp_max(1)
            scaled=h+alpha[...,None]*(old-h)
            def transplant(vv,dd):
                x=h.clone()
                x[rows[pair],vv[pair]]=h[rows[pair],dd[pair]]
                return x
            norm=m.hidden_in[0]
            hn=norm(h)
            choices=[(None,h),(sm,old),(um,old),(am,old),(sm,older),(um,older),(am,older),
                     (sm,scaled),(um,scaled),(sm,transplant(v,ds)),(um,transplant(u,du))]
            for name,(mask,x) in zip(MODES,choices):
                alt=h if mask is None else torch.where(mask[...,None],x,h)
                if name.endswith("2") and t==2 or name.startswith("same") and not pair.any():
                    pred=torch.full_like(v,-999)
                else:
                    o=m._step(b,(fields,valid.float(),alt),layout)
                    assert torch.isfinite(o.distance_logits).all() and torch.isfinite(o.reach_logit).all()
                    pred=number(o)[rows,v]
                if name.startswith("same"):
                    pred[~pair]=-999
                add(a+name,pred)
                if name=="base":continue
                diff=(alt-h).norm(dim=-1)
                l2=diff.norm(dim=1)
                if name.startswith("size"):assert torch.allclose(l2,cap,atol=5e-6,rtol=1e-5)
                add(a+name+"L",l2)
                add(a+name+"N",(norm(alt)-hn).flatten(1).norm(dim=1))
                add(a+name+"K",(diff>0).sum(1))

def audit(x,sd,sp):
    with (REF/"counts.csv").open() as f:ref=list(csv.DictReader(f))
    checks=0
    for r in ref:
        if int(r["seed"])!=sd or r["split"]!=sp or r["role"]=="acceptMore":continue
        a=r["arm"]
        sel=(x["role"]==r["role"])&(x["phase"]==r["phase"])
        if r["part"]!="all":sel &= x["common"]
        if r["part"]=="stable_history":sel &= (x["sc"]+x["ac"]==0)
        assert sel.sum()==int(r["n"])
        for mode,base in (("base","intact"),("self","self"),("all","in")):
            pred=x[a+mode]
            for term,ok in (("correct",pred==x["z"]),("old",pred==x["d"]),("missed",pred<0)):
                assert (sel&ok).sum()==int(r[base+"_"+term]),(sd,sp,r,mode,term,(sel&ok).sum())
                checks+=1
    assert checks>0
    return checks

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
    tab=defaultdict(list)
    start=time.time()
    for i in range(0,500,32):
        es=[data[j] for j in range(i,min(i+32,500))]
        x=collate(es).inputs
        layout=models[0]._layout(x)
        states=[m.initial_state(x) for m in models]
        hist=[s[2] for s in states]
        times=set(t for e in es for t in (e.depth,e.depth+5,e.depth+50))
        for t in range(1,max(times)+1):
            past,hist=hist,[s[2] for s in states]
            out=[m._step(x,s,layout) for m,s in zip(models,states)]
            states=[o.state for o in out]
            if t>=2 and (t<max(e.depth for e in es) or t in times):
                assert all(torch.isfinite(s[2]).all() for s in states)
                measure(es,states,hist,past,[number(o) for o in out],models,t,tab,i)
        if smoke:break
    x={k:np.concatenate(v) for k,v in tab.items()}
    assert x["pair"].any() and len(set(map(len,x.values())))==1
    for k,v in x.items():
        if v.dtype.kind=="f":assert np.isfinite(v).all()
    for a in "CD":
        for mode in MODES:
            invalid=(x["t"]<3 if mode.endswith("2") else ~x["pair"] if mode.startswith("same") else np.zeros_like(x["pair"]))
            assert np.array_equal(x[a+mode]==-999,invalid)
    checks=0
    if not smoke:
        checks=audit(x,sd,sp)
        with (P/f"{sp}-{sd}.npz").open("xb") as f:np.savez_compressed(f,**x)
    print(sd,sp,len(x["t"]),checks,round(time.time()-start,1),flush=True)

if __name__=="__main__":
    if sys.argv[1]=="check":
        for sp in ("sparse","depth20"):run((42,sp,True))
    elif sys.argv[1]=="full":
        with get_context("fork").Pool(4) as pool:
            pool.map(run,[(sd,sp,False) for sp in ("sparse","depth20") for sd in SEEDS])
        print("FINISHED",flush=True)
