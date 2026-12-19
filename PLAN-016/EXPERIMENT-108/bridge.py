"""Read-only paired comparison; run with 103 and 107 on PYTHONPATH."""
from bias import *
from stage1_model import _gather_nodes
from functools import partial
from collections import Counter
from multiprocessing import get_context
from frozen_long_probes import steady_site,one_site
torch.set_float32_matmul_precision("highest")
DIR=Path(__file__).resolve().parent
def layer(mod,ctx,nodes,indices,types,mask,emb):
    b,n,k=indices.shape
    q,key,value=mod.qkv(mod.ln_attn(nodes)).chunk(3,dim=-1)
    keys=_gather_nodes(key,indices).reshape(b,n,k,4,64)
    scores=(q.reshape(b,n,1,4,64)*keys).sum(-1)*.125
    scores=scores+F.embedding(types,mod.edge_score(emb))
    att=scores.masked_fill(~mask.unsqueeze(-1),torch.finfo(scores.dtype).min).softmax(2)
    if ctx["head"]==-1:
        ctx["att"]=att
    elif ctx["head"]==4:
        att=ctx["ref"]
    else:
        j=ctx["head"]
        att[:,:,:,j]=ctx["ref"][:,:,:,j]
    vals=_gather_nodes(value,indices)+F.embedding(types,mod.edge_value(emb))
    msg=(att.unsqueeze(-1)*vals.reshape(b,n,k,4,64)).sum(2).reshape(b,n,-1)
    z=nodes+mod.attn_gate.sigmoid()*mod.out(msg)
    return z+mod.ff_gate.sigmoid()*mod.ff(mod.ln_ff(z)),att[:,:,0].mean(-1)

def truth(o,x,y):
    z=torch.where(o.reach_logit>=0,o.distance_logits.argmax(-1),-1)
    return torch.where(x.source,y,z)
def gap(o,y):
    lg=o.distance_logits
    return lg.gather(-1,y[...,None]).squeeze(-1)-lg.masked_fill(F.one_hot(y,lg.shape[-1]).bool(),-torch.inf).amax(-1)
def write(name,rows):
    with open(DIR/(name+".csv"),"x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
def init(sd,a,sp):
    m,dig=load(sd,a)
    db=reference(a,sd,sp,dig)
    ctx=dict(head=-1)
    m.layers[1].forward=partial(layer,m.layers[1],ctx)
    return m,ctx,db
def each(sp):
    data=CachedGraphs(ROOT/"plan014-stage1-wide-cache",sp,wide=True)
    assert data.meta["payload_sha256"]==json.loads((HIST/"spec.json").read_text())["payloads"][sp]
    assert len(data)==500
    for i in range(0,500,32):
        es=[data[k] for k in range(i,min(i+32,500))]
        b=collate(es)
        yield i,es,b
def choose(seq,ix):
    return torch.stack(seq)[ix-1,torch.arange(len(ix))]
def align(m,b,es,ctx,layout):
    ctx["head"]=-1
    state=m.initial_state(b.inputs); history=[]; ys=[]
    for j in range(int(b.depth.max())):
        o=m._step(b.inputs,state,layout)
        state=o.state
        history.append(state)
        ys.append(truth(o,b.inputs,b.distance[-1]))
    return tuple(choose(s,b.depth) for s in zip(*history)),choose(ys,b.depth)
def gpu(db,es,n,k):
    def ref(e):
        a=db[str(e.seed)][e.depth-1:e.depth+k]
        y=np.where(a[:,:,1]>0,a[:,:,0].astype(int),-1)
        # The source read by the next round is clamped, unlike the archived head output.
        y[:,e.source]=e.base
        return np.pad(y,((0,0),(0,n-len(e.neighbors))))
    return torch.from_numpy(np.stack([ref(e) for e in es],1))

@torch.no_grad()
def freeze(job):
    sd,arm,sp,test=job
    start=time.time()
    m,c,db=init(sd,arm,sp)
    rows=defaultdict(Counter)
    for bi,es,b in each(sp):
        x=b.inputs; y=b.distance[-1]; layout=m._layout(x)
        valid=x.valid&~x.source
        cohort=(torch.arange(len(es))+bi>=100)[:,None]
        h,atH=align(m,b,es,c,layout)
        o=m._step(x,h,layout)
        c["ref"]=c["att"]
        hist=gpu(db,es,y.shape[1],100)
        for head in (-1,0,1,2,3,4):
            c["head"]=head
            state=o.state
            held=(atH==y)&(truth(o,x,y)==y)
            seq=[atH,truth(o,x,y)]
            for step in range(2,101):
                nxt=m._step(x,state,layout)
                state=nxt.state
                val=truth(nxt,x,y)
                seq.append(val)
                held &= val==y
                if step in (5,20,50,100):
                    assert bool(finite(nxt).all())
                    if head==-1:
                        if step==5:baseline={}
                        baseline[step]=val
                    good=val==y
                    base=baseline[step]==y
                    clean=atH==y
                    for label,mask in (("all",valid),("rest",valid&cohort)):
                        rows[label,step,head].update({k:int((v&mask).sum()) for k,v in dict(n=mask,h=clean,
                          correct=good,held=held,h_end=clean&good,hurt=base&~good,saved=good&~base,
                          ref=(hist[step]==y),different=(hist[step]!=baseline[step])).items()})
            if head==-1:
                control=torch.stack(seq)
                for label,mask in (("all",valid),("rest",valid&cohort)):
                    rows[label,100,head].update(trace_mismatch=int(((control!=hist)&mask).sum()),trace_n=int(mask.sum())*101)
    # Add explicit zeros on branches where trace comparisons do not apply.
            if test and head==0: break
        if test:break
    records=[dict(seed=sd,arm=arm,split=sp,part=l,step=k,head=j,trace_n=0,trace_mismatch=0)|dict(r) for (l,k,j),r in rows.items()]
    if not test:write(f"freeze-{sp}-{sd}-{arm}",records)
    db.close()
    print(sd,arm,sp,round(time.time()-start,1),[r["correct"] for r in records if r["step"]==100 and r["part"]=="all"],flush=True)

if __name__=="__main__":
    if sys.argv[1]=="test":freeze((42,"C","sparse",True))
    else:
        with get_context("fork").Pool(5) as pool:pool.map(freeze,[(s,a,sys.argv[1],False) for s in SEEDS for a in "CD"])
