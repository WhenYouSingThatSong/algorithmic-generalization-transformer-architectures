"""Separate linear readouts per weight, reference task and label. At test, no tuning."""
from far import *
from sklearn.metrics import average_precision_score,roc_auc_score
import pandas as pd
def sample(M,k,L):
    x=collate(L).inputs;s=M.initial_state(x);layout=M._layout(x)
    stop=torch.tensor([horizon(k,e) for e in L]);max_t=int(stop.max())
    n=x.valid.shape[1]
    y=torch.stack([target(L,t) for t in range(max_t+1)])
    hist=[y[0]];features=[];hidden=[];keys=[]
    for t in range(1,max_t+1+(2 if k in focal else 0)):
        z=M._step(x,s,layout);p=hard(z,x);b=hist[-1];hist.append(p)
        s=z.state
        if t>max_t:continue
        q=z.distance_logits.softmax(-1);top=q.topk(2,-1).values;rp=s[1]
        obs=[p.float(),b.float(),(p!=b).float(),(p<b).float(),(p<0).float(),(b<0).float(),
          torch.full_like(rp,t),x.base[:,None].expand_as(rp),x.edge_mask.sum(2).float(),rp,top[...,0],top[...,1],
          -(q*q.clamp_min(1e-30).log()).sum(-1),z.distance,z.self_attention if hasattr(z,'self_attention') else z.pred_prob.max(-1).values]
        r,v=(x.valid&~x.source&(y[t]>=0)&(t<=stop[:,None])).nonzero(as_tuple=True)
        features.append(torch.cat([torch.stack(obs,-1)[r,v],s[0][r,v]],-1).numpy())
        hidden.append(s[2][r,v].numpy())
        keys.append(torch.stack([r,v,torch.full_like(r,t)],dim=-1))
    p=torch.stack(hist);idx=torch.cat(keys)
    g,v,t=idx.T;a=y[t,g,v];b=p[t,g,v];u=(t+1).clamp_max(max_t)
    back=torch.where(t<stop[g],(y[u,g,v]==p[u,g,v]).long(),-1)
    tab=pd.DataFrame(dict(g=g.numpy(),v=v.numpy(),t=t.numpy(),bad=(b!=a).numpy(),back=back.numpy(),move=(a!=y[u,g,v]).numpy()))
    assert len(tab)==len(tab.drop_duplicates(['g','v','t']))
    if k in focal:
        np.savez_compressed(out/(k+'-hist.npz'),**{str(e.seed):p[:int(stop[i])+3,i,:len(e.neighbors)].numpy().astype(np.int16) for i,e in enumerate(L)})
    return tab,np.concatenate(features),np.concatenate(hidden)
def label(tab,name):
    bad=tab.bad.to_numpy()
    if name=='error':return np.ones(len(tab),bool),bad
    y=tab.back.to_numpy()
    return bad&(y>=0),y==1
def feat(q,idx,kind):
    return q[1][idx] if kind=='fields' else np.concatenate([q[1][idx],q[2][idx]],1)
def fit(q,idx,name,kind):
    tab=q[0];sel,y=label(tab,name);idx=idx&sel
    g=tab.g.to_numpy()
    meta=dict(train=idx.sum(),posfit=y[idx].sum(),gfit=np.unique(g[idx]).size,pgfit=np.unique(g[idx&y]).size)
    if len(np.unique(y[idx]))!=2:return None,meta
    z=feat(q,idx,kind).astype('float64');mu=z.mean(0);sd=np.maximum(z.std(0),1e-4)
    z-=mu;z/=sd
    offset=y[idx].mean()
    w=np.linalg.solve(z.T@z+np.eye(z.shape[1])*(len(z)*.001),z.T@(y[idx]-offset))
    assert np.isfinite(w).all()
    return (w/sd,offset-mu@(w/sd)),meta
def score(model,q,idx,desc,rows):
    (par,meta)=model;tab=q[0];g=tab.g.to_numpy()
    keep,y=label(tab,desc['label']);idx=idx&keep
    x=feat(q,idx,desc['kind'])
    val=x@par[0]+par[1] if par is not None else None
    if val is not None:assert np.isfinite(val).all()
    for sub in (['all'] if desc['label']=='error' else ['all','fixed','moved']):
        sel=np.ones(len(x),bool) if sub=='all' else tab.move.to_numpy()[idx]==(sub=='moved')
        Y=y[idx][sel];G=g[idx][sel]
        row=dict(**desc,**meta,sub=sub,n=len(Y),pos=Y.sum(),graphs=np.unique(G).size,posgraphs=np.unique(G[Y]).size,ap=None,auc=None)
        if val is not None and np.unique(Y).size==2:
            row.update(ap=average_precision_score(Y,val[sel]),auc=roc_auc_score(Y,val[sel]))
        rows.append(row)
def runfar():
    arm=sys.argv[2];sd=int(sys.argv[3]);M=load(arm,sd);rows=[];fitted={};tim=monotonic()
    pools={k:graphs_far(k) for k in refs}
    R={k:sample(M,k,pools[k]) for k in refs}
    for k,q in R.items():
        t=q[0]
        for name in ['error','back']:
            for kind in ['fields','both']:
                d=dict(src=k,label=name,kind=kind)
                for f in range(4):
                    j=t.g.to_numpy()%4==f
                    assert set(t.g[j]).isdisjoint(set(t.g[~j]))
                    score(fit(q,~j,name,kind),q,j,dict(**d,test=k,fold=f),rows)
                fitted[k,name,kind]=fit(q,np.ones(len(t),bool),name,kind)
    for k in refs+farlist:
        if k in R:q=R[k]
        else:
            G=graphs_far(k);q=sample(M,k,G)
            if k in focal:pairs(M,sd,k,G)
        for (src,name,kind),model in fitted.items():
            if k!=src:score(model,q,np.ones(len(q[0]),bool),dict(src=src,label=name,kind=kind,test=k,fold=-1),rows)
        print(k,arm,sd,len(q[0]),round(monotonic()-tim,1),flush=True)
        del q
    assert len(rows)==144,len(rows)
    save('ap.csv',rows)
    if tables['events']:save('pair.csv',tables['events'])
    print('finished',arm,sd,flush=True)
if __name__=='__main__':runfar()
