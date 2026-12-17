"""Post-hoc shared hard fields. Reference decisions come from archived FR on GPU.
Each arm keeps its own hidden trajectory, computed on CPU.
"""
from micro import *
from stage1_model import _gather_nodes

def path(mod,c,level,nodes,indices,types,mask,emb):
    b,n,k=indices.shape
    q,key,value=mod.qkv(mod.ln_attn(nodes)).chunk(3,dim=-1)
    keys=_gather_nodes(key,indices).reshape(b,n,k,4,64)
    scores=(q.reshape(b,n,1,4,64)*keys).sum(-1)*.125+F.embedding(types,mod.edge_score(emb))
    att=scores.masked_fill(~mask.unsqueeze(-1),torch.finfo(scores.dtype).min).softmax(2)
    vals=(_gather_nodes(value,indices)+F.embedding(types,mod.edge_value(emb))).reshape(b,n,k,4,64)
    if c['mode']=='ref':
        c[level]=att,vals
    if c['mode'] in ('a'+level,'av'+level):att=c[level][0]
    if c['mode'] in ('v'+level,'av'+level):vals=c[level][1]
    msg=(att.unsqueeze(-1)*vals).sum(2).reshape(b,n,-1)
    z=nodes+mod.attn_gate.sigmoid()*mod.out(msg)
    return z+mod.ff_gate.sigmoid()*mod.ff(mod.ln_ff(z)),att[:,:,0].mean(-1)

@torch.no_grad()
def compare(sd):
    start=time.time()
    sp='sparse'
    models=[]
    for a in 'CD':
        m,dig=load(sd,a)
        db=reference(a,sd,sp,dig)
        models.append((m,db))
    assert torch.equal(models[0][0].distance_codebook,models[1][0].distance_codebook)
    tab=defaultdict(Counter)
    for bi,es,b in each(sp):
        if bi+len(es)<=100:continue
        y=b.distance[-1].long()
        x=b.inputs
        valid=x.valid&~x.source
        use=valid&((torch.arange(len(es))+bi>=100)[:,None])
        assert bool(b.reached[-1][valid].all())
        old=[];h=[];actual=[]
        for m,db in models:
            ref=gpu(db,es,y.shape[1],50)
            old.append([ref[k] for k in (5,50)])
            layout=m._layout(x)
            st,prev=align(m,b,es,{},layout)
            hs=[];original=[]
            for j in range(51):
                if j in (5,50):
                    hs.append(st[2])
                    original.append(prev)
                if j<50:
                    o=m._step(x,st,layout)
                    st=o.state;prev=truth(o,x,y)
            h.append(hs)
            actual.append(original)
        for ix,k in enumerate((5,50)):
            common=use&(old[0][ix]==y)&(old[1][ix]==y)
            pressure=[flags(rows[ix],b,valid)[0] for rows in old]
            controls=[]
            tests=[]
            for ia,(m,db) in enumerate(models):
                layout=m._layout(x)
                def fields(z):
                    return m.distance_codebook[z.clamp_min(0)],(z>=0).float(),h[ia][ix]
                def run(z):
                    return truth(m._step(x,fields(z),layout),x,y)
                controls.append(run(y)==y)
                ctx=dict(mode="ref")
                native=[l.forward for l in m.layers]
                check=run(old[0][ix])
                try:
                    for i,l in enumerate(m.layers,1):l.forward=partial(path,l,ctx,str(i))
                    assert torch.equal(run(y)==y,controls[-1])
                    out={}
                    for origin,rows in zip("CD",old):
                        for mode in ("none","a1","v1","av1","a2","v2","av2"):
                            ctx["mode"]=mode
                            pred=run(rows[ix])
                            if origin=="C" and mode=="none":assert torch.equal(pred,check)
                            out[origin,mode]=pred==y
                finally:
                    for l,f in zip(m.layers,native):l.forward=f
                tests.append(out)
            keep=controls[0]&controls[1]
            for src,origin in enumerate("CD"):
                exposed=common&pressure[src]
                for name,q in (("raw",exposed),("both",exposed&keep),
                    ("aligned",exposed&keep&(actual[0][ix]==y)&(actual[1][ix]==y)),
                    ("only",exposed&keep&~pressure[1-src])):
                    for mode in ("none","a1","v1","av1","a2","v2","av2"):
                        pc,pd=[a[origin,mode] for a in tests]
                        r=tab[k,origin,name,mode]
                        r.update(n=int(q.sum()),C=int((q&pc).sum()),D=int((q&pd).sum()),
                            onlyD=int((q&pd&~pc).sum()),onlyC=int((q&pc&~pd).sum()))
    for _,db in models:db.close()
    rows=[dict(seed=sd,step=k,src=o,part=p,mode=g,**r) for (k,o,p,g),r in tab.items()]
    write(f"shared-{sd}",rows)
    print(sd,len(rows),round(time.time()-start,2),flush=True)
if __name__=="__main__":
    with get_context("fork").Pool(4) as pool:pool.map(compare,SEEDS)
