from patch import *
from frozen_long_probes import steady_site,one_site

@torch.no_grad()
def paired(split,seed,test):
    rows=defaultdict(Counter)
    models=[];dbs=[]
    for arm in "CD":
        m,digest=load(seed,arm)
        models.append(m.cuda())
        dbs.append(reference(arm,seed,split,digest))
    for bi,es,b in batches(split):
        specs=[steady_site(ex) for ex in es]
        site=[]; hits=[]; sensitive=[]
        for j,ex in enumerate(es):
            use=specs[j]
            site.append(int(use[0]) if use else 0)
            d=ex.distance[-1].astype(int)
            ok=np.arange(len(d))!=ex.source
            for db in dbs:
                dec=db[str(ex.seed)][ex.depth+49:ex.depth+51]
                ok &= ((dec[:,:,0]==d)&dec[:,:,1].astype(bool)).all(0)
            ok &= use is not None and ok[site[-1]]
            down=ok&(ex.neighbors==site[-1]).any(1)
            hits.append(np.pad(down,(0,b.inputs.valid.shape[1]-len(d))))
            keep=[]
            for delta in (-1,1):
                y=d.copy(); y[site[-1]]+=delta
                bad=np.where(ex.neighbors>=0,y[ex.neighbors]+ex.weights,10000).min(1)!=d
                keep.append(np.pad(down&bad,(0,b.inputs.valid.shape[1]-len(d))))
            sensitive.append(keep)
        x=b.inputs
        valid=torch.tensor(np.stack(hits),device="cuda")
        relevant=torch.tensor(np.stack(sensitive),device="cuda")
        sites=torch.tensor(site,device="cuda")
        incoming=(x.neighbors==sites[:,None,None])&x.edge_mask
        target=b.distance[-1].long()
        for arm,m,db in zip("CD",models,dbs):
            state=m.initial_state(x)
            layout=m._layout(x)
            states=[]
            for t in range(int(b.depth.max())+50):
                state=m._step(x,state,layout).state
                states.append(state)
            early=select(states,b.depth+50)
            originals=[ly.forward for ly in m.layers]
            ctx={}
            for j,ly in enumerate(m.layers,1): ly.forward=partial(block,ly,"L"+str(j),ctx)
            for idelta,delta in enumerate((-1,1)):
                late,_=one_site(m,b,early,None,specs,"fields_h",delta)
                refs=[]
                for state in (early,late):
                    ctx.clear();ctx.update(tag="clean",capture=True,sel=valid)
                    o=m._step(x,state,layout)
                    refs.append(ctx.copy())
                    if state is early:
                        a=decisions(o).cpu().numpy()
                        assert all(np.array_equal(a[j,:len(e.neighbors)],db[str(e.seed)][e.depth+50]) for j,e in enumerate(es))
                for branch,st in enumerate((early,late)):
                    ctx.clear();ctx.update(other=refs[1-branch],capture=False,sel=valid)
                    raw=refs[branch]
                    vals=[]
                    for layer in ("L1","L2"):
                        att=raw[layer]["att"]
                        val=raw[layer]["vals"]
                        part=(att[:,:,1:,:,None]*val[:,:,1:]*incoming[:,:,:,None,None]).sum(2).flatten(2)
                        vals.extend([att[:,:,0].mean(-1),(att[:,:,1:].mean(-1)*incoming).sum(2),part.norm(dim=-1)])
                    modes=["base","L1A","L1V","L1AV","L2A","L2V","L2AV","L1Aall","L1Vall"]
                    results=[]
                    for tag in modes:
                        ctx["tag"]=tag
                        o=m._step(x,st,layout)
                        lg=o.distance_logits
                        ok=(lg.argmax(-1)==target)&(o.reach_logit>=0)
                        margin=lg.gather(2,target[:,:,None]).squeeze(-1)-lg.masked_fill(F.one_hot(target,lg.shape[-1]).bool(),-torch.inf).amax(-1)
                        results.extend([(~ok).float(),margin])
                    allvals=torch.stack([torch.ones_like(vals[0]),*vals,*results],-1)
                    keys="n self1 edge1 msg1 self2 edge2 msg2".split()+[x+s for x in modes for s in ("_bad","_margin")]
                    for zone,mask in [("all",valid),("critical",relevant[:,idelta])]:
                        first=(torch.arange(len(es),device="cuda")+bi<100)[:,None]
                        for part,mk in [("first100",mask&first),("rest400",mask&~first)]:
                            z=allvals[mk].double().sum(0).cpu().tolist()
                            assert all(math.isfinite(a) for a in z)
                            rows[arm,part,delta,zone,branch].update(dict(zip(keys,z)))
            for ly,f in zip(m.layers,originals):ly.forward=f
        if test:break
    for db in dbs:db.close()
    result=[dict(split=split,seed=seed,arm=a,partition=p,delta=d,zone=z,start=("dirty" if v else "clean"),**x)
        for (a,p,d,z,v),x in rows.items()]
    if not test:save(f"pulse-{split}-{seed}.csv",result)
    print(seed,split,len(result),flush=True)

if __name__=="__main__":
    for seed in SEEDS:
        paired(sys.argv[1],seed,"test" in sys.argv)
        if "test" in sys.argv:break
