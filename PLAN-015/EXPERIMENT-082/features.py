from common import *
def process(cases,key):
    groups=defaultdict(list)
    for g,(gid,_,h,l,p,y,v,par,reach,due,start) in enumerate(cases):
        T,U=p.shape
        N=len(y)
        ok=p==y
        # Inputs and outcomes at t. Never expose y, absolute correctness or future outputs to a probe.
        top=np.partition(l,-2,axis=-1)
        gap=top[:,:,-1]-top[:,:,-2]
        prob=soft(l)
        q=prob.max(-1)
        entropy=-(prob*np.log(np.maximum(prob,1e-30))).sum(-1)
        parent=np.zeros((T,U,7),dtype='f')
        diff=np.abs(np.diff(p,axis=0,prepend=p[:1]))
        for j,ids in enumerate(par):
            if not ids:continue
            parent[:,j]=columns(p[:,ids].min(1),p[:,ids].max(1),p[:,ids].mean(1),
                         q[:,ids].min(1),gap[:,ids].min(1),diff[:,ids].max(1),entropy[:,ids].mean(1))
        t,u=np.where(np.broadcast_to(v,(T-2,U)))
        t=t+1
        count=len(t)
        rc=reach[t,u] if reach is not None else np.zeros(count)
        dh=h[t,u]-h[t-1,u]
        core=columns(t,t+start,np.log1p(t),np.full(count,N),due[u],np.array(list(map(len,par)))[u])
        output=columns(core,p[t,u],p[t-1,u],diff[t,u],rc,q[t,u],entropy[t,u],gap[t,u],q[t-1,u],
                       entropy[t-1,u],gap[t-1,u],parent[t,u],parent[t-1,u],prob[t,u])
        arrays=dict(h=h[t,u],dh=dh,p=p[t,u],y=y[u],right=ok[t,u],after=ok[t+1,u],
                    clean=np.logical_and.accumulate(ok,0)[t,u],ret=~ok[t-1,u]&ok[t,u]&(t+3<T),
                    relapse=~(ok[t+1,u]&ok[np.minimum(t+2,T-1),u]&ok[np.minimum(t+3,T-1),u]),
                    core=core,output=output,group=np.full(count,g),local_move=columns(norm(dh),norm(h[t,u]),cos(h[t,u],h[t-1,u])),
                    output_logits=l[t,u],t=t)
        for k,a in arrays.items():groups[k].append(a)
    return {k:np.concatenate(v) for k,v in groups.items()}
def masks(z):
    ok=z['right']; nxt=z['after']
    return {'P3_wrong':(np.ones_like(ok),~ok),'P4_loss':(ok,~nxt),'P4_first':(z['clean'],~nxt),
            'P5_return':(~ok,nxt),'P5_relapse':(z['ret'],z['relapse'])}
def features(z,idx,name):
    return columns(*[z[k][idx] for k in name.split('+')])
def sample(m,cap=16000):
    x=np.where(m)[0]
    return np.random.default_rng(821).choice(x,cap,replace=False) if len(x)>cap else x
def decode(a,b,key):
    k=25 if key['split']=='DAG' else 144
    m=sample((a['p']>=0)&(a['t']%4==1))
    i=np.where((b['p']>=0)&(b['t']%4==1))[0]
    y=np.hstack([one(a[c][m],k) for c in ['p','y']])
    seen=np.isin(b['y'][i],np.unique(a['y'][m]))
    for feature in ('h','output_logits'):
        z=ridge(a[feature][m],y,b[feature][i]).reshape(len(i),2,k).argmax(-1)
        for group,rows in [('all',np.ones(len(i),bool)),('wrong',~b['right'][i]),('wrong_seen',~b['right'][i]&seen)]:
            j=i[rows];u=z[rows]
            put('values',**key,group=group,feature=feature,N=len(j),n_graphs=len(np.unique(b['group'][j])),support=seen[rows].sum(),
                P1=(u[:,0]==b['p'][j]).sum(),P2=(u[:,1]==b['y'][j]).sum(),P2_output=(u[:,1]==b['p'][j]).sum())
def predict(a,b,key):
    decode(a,b,key)
    for event,(train,target) in masks(a).items():
        mask,truth=masks(b)[event]
        i=sample(train)
        j=np.where(mask)[0]
        y=target[i]
        for m in ('core','output','h','dh','output+local_move','output+h+dh'):
            if len(np.unique(y))==2 and len(j):
                x=features(a,i,m)
                # Predict in chunks without retaining a giant design matrix.
                mu,s=stdfit(x)
                X=np.clip((x-mu)/s,-12,12)
                w=np.linalg.solve(X.T@X+len(i)*.1*np.eye(X.shape[1]),X.T@(y-y.mean()))
                preds=np.concatenate([np.clip((features(b,j0,m)-mu)/s,-12,12)@w+y.mean()
                                      for j0 in np.array_split(j,max(1,len(j)//8192))])
            else:preds=np.zeros(len(j))
            score(truth[j],preds,b['group'][j],y,**key,event=event,features=m)
