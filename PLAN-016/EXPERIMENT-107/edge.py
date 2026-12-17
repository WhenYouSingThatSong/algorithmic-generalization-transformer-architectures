from stage1_model import _gather_nodes
from patch import *
def block(layer,l,ctx,nodes,indices,types,mask,emb):
    tag=ctx["tag"]; old=ctx.get("other")
    scope=ctx["sel"][:,:,None,None]
    b,n,k=indices.shape
    q,key,value=layer.qkv(layer.ln_attn(nodes)).chunk(3,dim=-1)
    q=q.reshape(b,n,1,4,64)
    key=_gather_nodes(key,indices).reshape(b,n,k,4,64)
    vals=_gather_nodes(value,indices)+F.embedding(types,layer.edge_value(emb))
    vals=vals.reshape(b,n,k,4,64)
    if tag==l+"Q":q=torch.where(scope[...,None],old[l]["q"],q)
    if tag==l+"K":key=torch.where(scope[...,None],old[l]["key"],key)
    dot=(q*key).sum(-1)*.125
    bias=F.embedding(types,layer.edge_score(emb))
    att=(dot+bias).masked_fill(~mask.unsqueeze(-1),torch.finfo(dot.dtype).min).softmax(2)
    if tag in (l+"A",l+"AV","bothA"):att=torch.where(scope,old[l]["att"],att)
    if tag in (l+"V",l+"AV"):vals=torch.where(scope[...,None],old[l]["vals"],vals)
    if tag==l+"Aall":att=old[l]["att"]
    if tag==l+"Vall":vals=old[l]["vals"]
    if tag in (l+"edge",l+"rest"):
        # For immediate recipients only, transplant mass on the edited edge,
        # or transplant the conditional distribution over its complement.
        chosen=ctx["chosen"]
        donor=old[l]
        x,y=(donor,dict(att=att,dot=dot,bias=bias)) if tag==l+"edge" else (dict(att=att),donor)
        otherlogits=(y["dot"]+y["bias"]).masked_fill(chosen|~mask.unsqueeze(-1),torch.finfo(dot.dtype).min)
        prop=otherlogits.softmax(dim=2)
        part=x["att"]*chosen
        mixed=part+prop*(1-part.sum(2,keepdim=True))
        att=torch.where(scope,mixed,att)
    msg=(att.unsqueeze(-1)*vals).sum(dim=2).reshape(b,n,-1)
    residual=layer.attn_gate.sigmoid()*layer.out(msg)
    nodes=nodes+residual
    end=nodes+layer.ff_gate.sigmoid()*layer.ff(layer.ln_ff(nodes))
    if ctx["capture"]:
        ctx[l]=dict(q=q,key=key,vals=vals,dot=dot,bias=bias,att=att,mid=nodes,end=end)
    return end,att[:,:,0].mean(dim=-1)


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
                    ctx.clear();ctx.update(other=refs[1-branch],capture=False,sel=valid,chosen=F.pad(incoming,(1,0)).unsqueeze(-1))
                    raw=refs[branch]
                    vals=[]
                    for layer in ("L1","L2"):
                        att=raw[layer]["att"]
                        val=raw[layer]["vals"]
                        part=(att[:,:,1:,:,None]*val[:,:,1:]*incoming[:,:,:,None,None]).sum(2).flatten(2)
                        vals.extend([att[:,:,0].mean(-1),(att[:,:,1:].mean(-1)*incoming).sum(2),part.norm(dim=-1)])
                    modes=["base","L1A","L1V","L1AV","L2A","L2V","L2AV","L1Aall","L1Vall","L1edge","L1rest","L2edge","L2rest"]
                    for name in ["L1","L2"]:
                        for stage in ["mid","end"]:
                            lm=m.distance_head(m.output_norm(raw[name][stage]))
                            vals.append((lm.argmax(-1)!=target).float())
                    results=[]
                    for tag in modes:
                        ctx["tag"]=tag
                        o=m._step(x,st,layout)
                        lg=o.distance_logits
                        ok=(lg.argmax(-1)==target)&(o.reach_logit>=0)
                        margin=lg.gather(2,target[:,:,None]).squeeze(-1)-lg.masked_fill(F.one_hot(target,lg.shape[-1]).bool(),-torch.inf).amax(-1)
                        results.extend([(~ok).float(),margin])
                    allvals=torch.stack([torch.ones_like(vals[0]),*vals,*results],-1)
                    keys="n self1 edge1 msg1 self2 edge2 msg2 lens1mid lens1end lens2mid lens2end".split()+[x+s for x in modes for s in ("_bad","_margin")]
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
    if not test:save(f"edge-{split}-{seed}.csv",result)
    print(seed,split,len(result),flush=True)

if __name__=="__main__":
    for seed in SEEDS:
        paired(sys.argv[1],seed,"test" in sys.argv)
        if "test" in sys.argv:break
