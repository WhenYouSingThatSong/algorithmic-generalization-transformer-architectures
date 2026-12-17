from bridge import *
def flags(y,b,valid):
    # One-hop reference on displayed decisions, source clamped.
    x=b.inputs
    j=x.neighbors.clamp_min(0)
    r=torch.arange(len(y))[:,None,None]
    val=y[r,j]
    cand=(val+x.weights).masked_fill(~x.edge_mask|(val<0),10000)
    pressure=cand.amin(2)!=b.distance[-1]
    corrupted=((val!=b.distance[-1][r,j])&x.edge_mask).any(2)
    assert not (valid&pressure&~corrupted).any()
    return pressure,corrupted

def assess(m,ctx,x,layout,baseline,original,donor,y):
    ctx["head"]=-1
    base=m._step(x,baseline,layout)
    ctx["ref"]=ctx["att"]
    out=m._step(x,original,layout)
    ok=(truth(out,x,y)==y)
    margin=gap(out,y)
    assert torch.equal(truth(base,x,y),truth(m._step(x,baseline,layout),x,y))
    records=[]
    for j in range(5):
        ctx["head"]=j
        alt=m._step(x,original,layout)
        hit=truth(alt,x,y)==y
        records.append(torch.stack((ok&~hit,~ok&hit,margin-gap(alt,y),ok),-1).double())
    assert torch.equal(truth(out,x,y),donor)
    res=torch.stack(records,2)
    assert torch.isfinite(res).all()
    return res
def put(tab,key,mask,res):
    z=res[mask].sum(0).tolist()
    for j,(hurt,saved,delta,good) in enumerate(z):
        tab[key+(j,)].update(n=int(mask.sum()),good=int(good),hurt=int(hurt),saved=int(saved),gap=delta)

@torch.no_grad()
def replay(job):
    sd,sp,test=job
    models=[init(sd,a,sp) for a in "CD"]
    tab=defaultdict(Counter)
    ti=time.time()
    for bi,es,b in each(sp):
        y=b.distance[-1].long()
        x=b.inputs
        valid=x.valid&~x.source
        assert b.reached[-1][valid].all()
        part=(torch.arange(len(es))+bi>=100)[:,None]
        layout=models[0][0]._layout(x)
        points=defaultdict(list)
        specs=[steady_site(e) for e in es]
        site=torch.tensor([s[0] if s else 0 for s in specs])
        rows=torch.arange(len(es))
        for m,c,db in models:
            assert torch.equal(m._layout(x)[-1],layout[-1])
            state,prev=align(m,b,es,c,layout)
            hist=gpu(db,es,y.shape[1],51)
            for k in range(52):
                o=m._step(x,state,layout)
                val=truth(o,x,y)
                if k in (5,50):points[k].append((state,prev,val,(hist[k]==prev)&(hist[k+1]==val)))
                state=o.state; prev=val
        for t,info in points.items():
            same=valid&(info[0][1]==y)&(info[1][1]==y)
            for (m,c,db),(st,prev,val,ag),arm in zip(models,info,"CD"):
                ok=valid&(prev==y)
                pressure,bad_in=flags(prev,b,valid)
                wrong=valid&(prev!=y)
                d,r,h=st
                fix=(torch.where(wrong[...,None],m.distance_codebook[y],d),torch.where(wrong,1.,r),h)
                response=assess(m,c,x,layout,fix,st,val,y)
                # No pooling across windows or between crossed risk sets.
                for label,mask in (("own",ok),("matched",same)):
                    for z,zone in (("harm",pressure),("other",bad_in&~pressure),("no_bad",~bad_in)):
                        put(tab,(arm,"rest",t,label,z),mask&zone&part,response)
                        if z=="harm":
                            # also require GPU/CPU agreement at target, direct inputs and next decision
                            near=ag[rows[:,None,None],x.neighbors.clamp_min(0)]
                            put(tab,(arm,"rest",t,label,"replay"),mask&zone&part&ag&(~x.edge_mask|near).all(2),response)
                if t!=50:continue
                elig=same&(info[0][2]==y)&(info[1][2]==y)
                use=elig[rows,site]&torch.tensor([s is not None for s in specs])
                down=elig&use[:,None]&((x.neighbors==site[:,None,None])&x.edge_mask).any(2)
                for delta in (-1,1):
                    clone=y.clone()
                    clone[rows,site]+=delta
                    crit=down&flags(clone,b,valid)[0]
                    edited,_=one_site(m,b,st,None,specs,"fields_h",delta)
                    c["head"]=-1
                    clean=truth(m._step(x,edited,layout),x,y)
                    res=assess(m,c,x,layout,st,edited,clean,y)
                    for label,subset in (("dev",~part),("rest",part)):
                        put(tab,(arm,label,50,"art",str(delta)),crit&subset,res)
        if test:break
    for _,_,db in models:db.close()
    result=[dict(seed=sd,split=sp,arm=a,part=p,step=k,zone=label,kind=z,head=j,**r) for (a,p,k,label,z,j),r in tab.items()]
    if not test:write(f"local-{sp}-{sd}",result)
    print(sd,sp,len(result),round(time.time()-ti,2),flush=True)

if __name__=="__main__":
    if sys.argv[1]=="test":replay((42,"sparse",True))
    else:
        with get_context("fork").Pool(4) as pool:pool.map(replay,[(sd,sys.argv[1],False) for sd in SEEDS])
