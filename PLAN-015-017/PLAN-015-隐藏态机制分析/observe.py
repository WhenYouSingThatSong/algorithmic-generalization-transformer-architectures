"""FR observations and fixed ridge probes. Outputs include exact graph split and eligible counts."""
from shared import *
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
def fit(tab,X,U,sm):
    rows=[]
    y=tab.y.to_numpy();p=tab.p.to_numpy();b=tab.b.to_numpy();err=p!=y
    F=tab.f.to_numpy();G=tab.g.to_numpy()
    for label,sel,Y in [('truth',y>=0,y),('read',p>=0,p),('prev',b>=0,b),('error',y>=0,err),('back',err&(F>=0),F)]:
        i=sel&(G%5!=0);j=sel&(G%5==0)
        base=dict(label=label,fit=int(i.sum()),test=int(j.sum()),gfit=np.unique(G[i]).size,gtest=np.unique(G[j]).size)
        cat=label in ('error','back')
        for code,m in [('fit',i),('test',j)]:
            if cat:
                q=m&(Y==1);base[code+'_pos']=q.sum();base[code+'_gpos']=np.unique(G[q]).size
        for kind,A in [('fields',X),('h',U),('both',None)]:
            row=dict(**base,kind=kind);rows.append(row)
            if not i.any() or not j.any() or (cat and (len(np.unique(Y[i]))<2 or len(np.unique(Y[j]))<2)):continue
            def part(m):
                return (A[m] if A is not None else np.column_stack([X[m],U[m]])).astype(np.float32)
            z=part(i);mu=z.mean(0);std=np.maximum(z.std(0),1e-4)
            z-=mu;z/=std
            b0=float(Y[i].mean())
            w=np.linalg.solve((z.T@z).astype(float)+np.eye(z.shape[1])*(len(z)*.001),z.T@(Y[i].astype(np.float32)-b0))
            del z
            yhat=(part(j)-mu)@(w/std)+b0
            truth=Y[j]
            if cat:
                row.update(ap=average_precision_score(truth,yhat),auc=roc_auc_score(truth,yhat))
                if label=='back':
                    for moved in (0,1):
                        q=tab.moved.to_numpy()[j]==moved
                        u=truth[q];g=G[j][q]
                        sub={**base,'kind':kind,'label':('back_fixed','back_moved')[moved],'test':len(u),
                             'gtest':np.unique(g).size,'test_pos':int(u.sum()),'test_gpos':np.unique(g[u==1]).size}
                        if len(np.unique(u))==2:sub.update(ap=average_precision_score(u,yhat[q]),auc=roc_auc_score(u,yhat[q]))
                        rows.append(sub)
            else:
                row.update(mae=np.mean(np.abs(yhat-truth)),hit=int(np.sum(np.rint(yhat)==truth)))
    return pd.DataFrame(rows)
def step(M,k,G,a,sd,sm):
    if sm:G=G[:14]
    G=sorted(G,key=lambda e:len(e.neighbors))
    hist=history(k,a,sd,G)
    logs=[];parts=[];hparts=[];xparts=[];lenses=[]
    handles=[l.register_forward_pre_hook(lambda mod,args:lenses.append(args[0])) for l in M.layers]
    handles.append(M.layers[-1].register_forward_hook(lambda mod,args,y:lenses.append(y[0])))
    for start in range(0,len(G),18):
        L=G[start:start+18];x=collate(L).inputs;layout=M._layout(x);s=M.initial_state(x)
        ids=torch.tensor([int(e.seed) for e in L]);lim=torch.tensor([stop(e,k) for e in L])
        b=target(L,0);last=None
        for t in range(1,int(lim.max())+1):
            lenses.clear();z=M._step(x,s,layout);assert len(lenses)==3
            p=hard(z,x);y=target(L,t)
            keep=x.valid&~x.source&(t<=lim[:,None]);r,c=keep.nonzero(as_tuple=True)
            q=z.distance_logits.softmax(-1);top=q.topk(2,-1).values;rp=z.state[1]
            obs=[p.float(),b.float(),(p!=b).float(),(p<b).float(),(p<0).float(),(b<0).float(),
                 torch.full_like(rp,t),x.base[:,None].expand_as(rp),x.edge_mask.sum(2).float(),rp,
                 top[...,0],top[...,1],-(q*q.clamp_min(1e-30).log()).sum(-1),z.distance,z.self_attention if hasattr(z,'self_attention') else z.pred_prob.max(-1).values]
            X=torch.cat((torch.stack(obs,-1),z.state[0]),-1)
            h=z.state[2]
            gap=(h-s[2]).norm(dim=-1)
            cos=torch.nn.functional.cosine_similarity(h,s[2],dim=-1)
            histread=torch.tensor(np.stack([np.pad(hist[e.seed][t],(0,p.size(1)-len(e.neighbors)),constant_values=-1) for e in L]))
            d=dict(g=ids[r],v=c,t=torch.full_like(r,t),y=y[r,c],p=p[r,c],b=b[r,c],diff=(histread!=p)[r,c],
                   dh=gap[r,c],norm=h.norm(dim=-1)[r,c],cos=cos[r,c],f=torch.full_like(r,-1),moved=(target(L,t+1)!=y)[r,c].long())
            for l,hid in enumerate(lenses):
                w=M.output_norm(hid);log=M.distance_head(w);reach=M.reach_head(w).squeeze(-1)
                if l==2:
                    assert torch.equal(log[keep],z.distance_logits[keep]) and torch.equal(reach[keep],z.reach_logit[keep])
                pred=torch.where(reach>=0,log.argmax(-1),-1)
                d['l'+str(l)]=pred[r,c]
            d={n:w.numpy() for n,w in d.items()}
            if last is not None:
                prev=last[0];prev['f'][:]=np.where(lim[last[1]].numpy()>=t,(p==y)[last[1],last[2]].numpy().astype(int),-1)
            last=(d,r,c)
            logs.append(d)
            mask=(ids[r]%5==0)|(((ids[r]*31+c*13+t*17)% (16 if k=='depth20' else 4))==0)
            parts.append((d,mask.numpy()))
            xparts.append(X[r[mask],c[mask]].numpy());hparts.append(h[r[mask],c[mask]].numpy())
            b=p;s=z.state
    for h in handles:h.remove()
    tab=pd.DataFrame({j:np.concatenate([d[j] for d in logs]) for j in logs[0]})
    tab['bad']=(tab.p!=tab.y).astype(int)
    tab['kind']=np.where(tab.f==-1,'end',np.where(tab.bad==1,np.where(tab.f,'back','staywrong'),np.where(tab.f,'stayright','break')))
    for l in range(3):tab['ok'+str(l)]=(tab['l'+str(l)]==tab.y).astype(int)
    assert (tab.ok2==1-tab.bad).all()
    keys=['g','v','t','y','p','b','f','diff','l0','l1','l2','norm','dh','cos']
    tab['sample']=np.concatenate([i for d,i in parts]) & (tab.y>=0)
    np.savez_compressed(out/(k+'-raw.npz'),**{n:tab[n].to_numpy() for n in keys+['sample','moved']})
    tab.groupby(['t','kind']).agg(n=('g','size'),graphs=('g','nunique'),wrong=('bad','sum'),mismatch=('diff','sum'),
         norm=('norm','sum'),delta=('dh','sum'),cos=('cos','sum'),lens0=('ok0','sum'),lens1=('ok1','sum'),lens2=('ok2','sum')).reset_index().to_csv(out/(k+'-lens.csv'),index=False)
    tab=tab[np.concatenate([i for d,i in parts]) & (tab.y>=0)].copy()
    keep=np.concatenate([d['y'][i] for d,i in parts])>=0
    fit(tab,np.concatenate(xparts)[keep],np.concatenate(hparts)[keep],sm).to_csv(out/(k+'-probe.csv'),index=False)
if __name__=='__main__':run(step,'obs')
