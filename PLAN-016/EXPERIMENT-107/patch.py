"""One step, paired within-checkpoint/time swaps. No parameter updates."""
from bias import *
from stage1_model import _gather_nodes
from functools import partial
from collections import Counter

def events(es,stores,who):
    times=[]; nodes=[]; active=[]
    for ex in es:
        y=ex.distance[-1]
        def good(db):
            a=db[str(ex.seed)][ex.depth-1:]
            return (a[:,:,0]==y)&a[:,:,1].astype(bool)
        c,d=[good(db) for db in stores]
        both=c&d
        risk=np.logical_and.accumulate(both,0)
        win=~c&d if who=="C" else ~d&c
        possible=win[2:]&risk[1:-1]
        possible[:,ex.source]=False
        ii=np.argwhere(possible)
        active.append(len(ii)>0)
        t,v=ii[0] if len(ii) else (0,0)
        times.append(int(t)+ex.depth+1) # previous state for outcome at H+2+t
        nodes.append(int(v))
    return [torch.tensor(x,device="cuda") for x in (times,nodes,active)]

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
    msg=(att.unsqueeze(-1)*vals).sum(dim=2).reshape(b,n,-1)
    residual=layer.attn_gate.sigmoid()*layer.out(msg)
    nodes=nodes+residual
    end=nodes+layer.ff_gate.sigmoid()*layer.ff(layer.ln_ff(nodes))
    if ctx["capture"]:
        ctx[l]=dict(q=q,key=key,vals=vals,dot=dot,bias=bias,att=att,mid=nodes,end=end)
    return end,att[:,:,0].mean(dim=-1)

@torch.no_grad()
def run(split,seed,test):
    models=[]; dbs=[]
    for arm in "CD":
        m,digest=load(seed,arm)
        models.append(m.cuda())
        dbs.append(reference(arm,seed,split,digest))
    res=defaultdict(Counter)
    sites=[]
    for bi,es,b in batches(split):
        x=b.inputs
        row=torch.arange(len(es),device="cuda")
        sets={who:events(es,dbs,who) for who in "CD"}
        for arm,m,db in zip("CD",models,dbs):
            layout=m._layout(x)
            states=[]; rec=[]; state=m.initial_state(x)
            for t in range(max(ex.depth for ex in es)+100):
                o=m._step(x,state,layout); state=o.state
                states.append(state); rec.append(decisions(o))
            intact(es,rec,db,False)
            full=torch.stack(rec)
            for who,(ts,v,take) in sets.items():
                if not take.any():continue
                target=(row,v)
                y=b.distance[-1][target].long()
                parent=b.parents[-1][target]
                sel=F.one_hot(v,x.valid.shape[1]).bool()
                incoming=((x.neighbors[target][:,:,None]==torch.arange(sel.shape[1],device="cuda"))&x.edge_mask[target][:,:,None]).any(1)
                sub=take.nonzero().flatten()
                if arm=="C":
                    for j in sub.tolist():sites.append(dict(split=split,seed=seed,who=who,graph=es[j].seed,node=int(v[j]),H=es[j].depth,outcome=int(ts[j])+1))
                times=[b.depth,ts]
                inputs=[select(states,z) for z in times]
                for i,st in enumerate(inputs):
                    o=m._step(x,st,layout)
                    assert torch.equal(decisions(o),full[times[i],row])
                before=[ly.forward for ly in m.layers]
                ctx={}
                for j,ly in enumerate(m.layers,1):ly.forward=partial(block,ly,"L"+str(j),ctx)
                refs=[]; scores=[]
                for i,st in enumerate(inputs):
                    ctx.clear();ctx.update(tag="clean",capture=True,sel=sel)
                    o=m._step(x,st,layout)
                    assert torch.equal(decisions(o),full[times[i],row])
                    refs.append(ctx.copy());scores.append(o.distance_logits[target])
                for i,st in enumerate(inputs):
                    time="late" if i else "early"
                    other=refs[1-i]; otherstate=inputs[1-i]
                    def log(table,name,metrics):
                        keys=list(metrics)
                        vec=torch.stack([metrics[k].double()[take].sum() for k in keys]).cpu().tolist()
                        assert all(math.isfinite(z) for z in vec)
                        res[table,who,arm,time,name].update(n=len(sub),**dict(zip(keys,vec)))
                    for layer in ["L1","L2"]:
                        cap=refs[i][layer]
                        mask=parent.float()[:,:,None]
                        multi=mask.sum(1).clamp_min(1)
                        att=cap["att"][target]
                        metrics={"self":att[:,0],"best":(att[:,1:]*mask).sum(1)}
                        for term in ("dot","bias"):
                            z=cap[term][target]
                            metrics[term]=z[:,0]-(z[:,1:]*mask).sum(1)/multi
                        for j in range(4):log("heads",layer+"h"+str(j),{k:w[:,j] for k,w in metrics.items()})
                        for key in ["mid","end"]:
                            logits=m.distance_head(m.output_norm(cap[key][target]))
                            log("lens",layer+key,dict(hit=logits.argmax(-1)==y,p=logits.softmax(-1)[row,y]))
                    # Only diagnostic readout, not a learned probe.
                    logits=m.distance_head(st[2][target])
                    log("lens","h",dict(hit=logits.argmax(-1)==y,p=logits.softmax(-1)[row,y]))
                    ctx.clear();ctx.update(other=other,capture=False,sel=sel)
                    for tag in (["base","self_h","self_fields","in_h","in_fields","in_all","self_all","all_h","all_fields","all","rand_h","bothA"]+
                                [l+k for l in ("L1","L2") for k in ("A","Q","K","V","AV","Aall","Vall")]):
                        ctx["tag"]=tag
                        state=st
                        if tag=="all":state=otherstate
                        elif tag=="rand_h":
                            h=st[2]; delta=otherstate[2]-h
                            rnd=F.normalize(torch.randn_like(h),dim=-1)*delta.norm(dim=-1,keepdim=True)
                            state=(*st[:2],h+sel[:,:,None]*rnd)
                        elif "_" in tag:
                            zone,field=tag.split("_")
                            where=dict(self=sel,incoming=incoming,all=x.valid).get(zone,incoming)
                            state=tuple(torch.where(where if k==1 else where[:,:,None],new,old)
                                  if field=="all" or (field=="h")== (k==2) else old
                                  for k,(old,new) in enumerate(zip(st,otherstate)))
                        o=m._step(x,state,layout)
                        logits=o.distance_logits[target]
                        hit=(logits.argmax(-1)==y)&(o.reach_logit[target]>=0)
                        margin=logits[row,y]-logits.masked_fill(F.one_hot(y,logits.shape[1]).bool(),-torch.inf).amax(-1)
                        if tag=="base":
                            assert torch.equal(logits,scores[i])
                            assert (hit[take]==(not i or who!=arm)).all()
                        if tag=="all":assert torch.equal(logits,scores[1-i])
                        log("swap",tag,dict(hit=hit,margin=margin))
                for ly,f in zip(m.layers,before):ly.forward=f
        if test:break
    for db in dbs:db.close()
    for table in ("heads","lens","swap"):
        rows=[dict(split=split,seed=seed,first_wrong=w,arm=a,time=t,variant=v,**d)
              for (name,w,a,t,v),d in res.items() if table==name]
        if not test:save(f"{table}-{split}-{seed}.csv",rows)
    if not test:save(f"events-{split}-{seed}.csv",sites)
    print(seed,split,len(sites),flush=True)

if __name__=="__main__":
    split=sys.argv[1]; test="test" in sys.argv[2:]
    for seed in (SEEDS[:1] if test else SEEDS):
        torch.manual_seed(seed)
        run(split,seed,test)
