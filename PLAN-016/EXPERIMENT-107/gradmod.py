from bias import *
torch.set_float32_matmul_precision("highest")
def pack(names,grads):
    rows=defaultdict(list)
    for (name,p),g in zip(names,grads):
        if g is None: g=torch.zeros_like(p)
        if name.startswith("layers."):
            _,i,k,*_=name.split(".")
            layer="L"+str(int(i)+1)
            if k=="qkv":
                for tag,v in zip("QKV",g.chunk(3,0)): rows[layer+tag].append(v.flatten())
                continue
            label=layer+("_"+k if k in ("edge_score","edge_value","out","attn_gate") else "_rest")
        elif name.startswith(("hidden_in","hidden_gate")): label=name.split(".")[0]
        elif name.startswith("pred_"):label="pred"
        elif name.startswith(("reach_head","distance_head")):label="decoders"
        else:label="misc"
        rows[label].append(g.flatten())
    return {k:torch.cat(v) for k,v in rows.items()}

def study(seed,arm,events):
    m,digest=load(seed,arm)
    m.cuda()
    names=list(m.named_parameters())
    versions=[p._version for name,p in names]
    rows=defaultdict(list)
    for j in range(32):
        ev=events[8*j:8*j+8]
        sizes=ev[0][3]; T=ev[0][2]
        assert all(e[0]==j and e[2]==T and e[3]==sizes for e in ev)
        b=collate([e[1] for e in ev]*2).to("cuda")
        def hook(t,*state):
            ps=[(i+8,s.target,s.donor) for i,(_,ex,_,_,s) in enumerate(ev) if s.t==t]
            return transplant(state,*torch.tensor(ps,device="cuda").T) if ps else None
        outs=m(b.inputs,max(e[4].t for e in ev)+1,hook)
        losses=[]
        for i,(_,ex,_,_,s) in enumerate(ev):
            n=len(ex.neighbors)
            t=s.t+1; o=outs[t-1]
            size,num=sizes[t]
            tr,reach,parent=b.target(t)
            index=[i,i+8]
            dl=distance_loss_per_node(o,tr,reach)[index,:n]/num
            pl=-(1e-8+(o.pred_prob[index,:n]*parent[index,:n]).sum(-1)).log()*reach[index,:n]/num
            rl=F.binary_cross_entropy_with_logits(o.reach_logit[index,:n],reach[index,:n].float(),reduction="none")/size
            loss=torch.stack([dl,pl,rl],2)/T
            role=next(groups(ex,s,T)).cuda()
            losses.append(torch.stack([(loss[1]-loss[0])[role==k].sum(0) for k in range(3)]))
        z=torch.stack(losses).sum(0)
        for pos,label in enumerate(GROUP[:3]):
            gs=[]
            for loss in z[pos]:
                g=torch.autograd.grad(loss,[p for _,p in names],allow_unused=True,retain_graph=True)
                gs.append(pack(names,g))
            for key in list(gs[0])+["total"]:
                d,p,r=[x[key] if key!="total" else torch.cat(list(x.values())) for x in gs]
                vals=torch.stack([d.norm(),p.norm(),r.norm(),(d+p+r).norm(),d@p])
                rows[label,key].append(vals.detach())
        del outs,z,losses
    assert versions==[p._version for _,p in names]
    result=[]
    for (label,key),values in rows.items():
        a=torch.stack(values).cpu().numpy()
        assert np.isfinite(a).all()
        ok=(a[:,0]>1e-9)&(a[:,1]>1e-9)
        cos=a[ok,4]/(a[ok,0]*a[ok,1])
        result.append(dict(seed=seed,arm=arm,role=label,module=key,**dict(zip(
           ("distance","pred","reach","all"),a[:,:4].mean(0))),batches=int(ok.sum()),cos=cos.mean() if len(cos) else ""))
    save(f"grad-{seed}-{arm}.csv",result)
    print(seed,arm,[x["all"] for x in result if x["module"]=="total"],flush=True)
if __name__=="__main__":
    events=list(design())
    for seed in SEEDS:
        for arm in "CD": study(seed,arm,events)
