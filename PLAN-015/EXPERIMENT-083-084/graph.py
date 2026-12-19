"""Free-running C only. Stable period first errors are defined relative to the start of the window."""
from shared import *
def records(root,split,s):
    if split=='DAG':
        for f in sorted((root/'dag').glob(f'DAG-{s}-*.npz')):
            m,z=read(f,'pred h logits due y labels')
            p=z['pred'][:,:,3].astype(int)
            put('replica',split=split,seed=s,file=m['file'],initial=m['expected'],cpu=m['now'],different=m['diff'],H='',last='',denom='')
            yield m['file'],m['weight'],z['h'],z['logits'],p,z['y'],z['due']>1,m['parents'],int(z['due'].max()),z
    else:
        m,z=read(root/'bf_full'/f'BF-{s}-{split}.npz','src valid h logits pred target graph depth neighbors weights'+(' reached' if root==D else ''))
        if root==D:
            assert m['exact_cpu_repeat']
            e=m['drift']
            put('replica',split=split,seed=s,file='all',initial=m['through_H'][1],cpu='',different=m['through_H'][0],H=e[0][0],last=e[-1][0],denom=e[-1][1])
        for i,(gid,H) in enumerate(zip(z['graph'],z['depth'])):
            H=int(H)
            v=z['valid'][i]
            src=z['src'][i,v]
            p=z['pred'][:H+100,i][:,v]
            p=np.where(p[:,:,1]>0,p[:,:,0].astype(int),-1)
            par=[[int(u) for u,w in zip(adj,ws) if w>0] for adj,ws in zip(z['neighbors'][i,v],z['weights'][i,v])]
            y=z['target'][H,i,v].astype(int)
            p[:,src]=y[src]
            truth=None
            if root==D:
                assert z['reached'][H,i,v].all()
                truth=np.where(z['reached'][:H+1,i][:,v],z['target'][:H+1,i][:,v],-1).astype(int)
                assert np.array_equal(truth[-2],truth[-1])
            yield int(gid),m['weight'],z['h'][:H+100,i][:,v],z['logits'][:H+100,i][:,v],p,y,~src,par,H,truth
def train(cases,k):
    x=[];l=[];y=[]
    for g,w,h,lgt,p,gt,v,par,H,_ in cases:
        idx=np.arange(H,len(p)-1,4)
        i,j=np.where((p[idx]>=0)&v)
        x.append(h[idx[i],j]);l.append(lgt[idx[i],j]);y.append(gt[j])
    x,l,y=map(np.concatenate,(x,l,y))
    j=np.random.default_rng(821).choice(len(x),min(16000,len(x)),replace=False)
    t=np.eye(k)[y[j]]
    return fit(x[j],t),fit(l[j],t),set(y[j])
def process(split,s):
    meta=dict(split=split,seed=s)
    dag=split=='DAG'
    a=list(records(A,split,s));b=list(records(D,split,s))
    assert len(a)==len(b)==(24 if dag else 32)
    assert len({v[1] for v in a+b})==1 and len({v[0] for v in a+b})==len(a+b)
    ph,pl,seen=train(a,25 if dag else 144)
    phase=defaultdict(list);ev=[]; stats=defaultdict(list)
    for g,w,h,l,p,y,v,par,H,z in b:
        # Time index i is zero-based. A move evaluated at i uses only h[i], h[i-1].
        step=np.vstack([np.full(len(y),np.nan),np.linalg.norm(np.diff(h,axis=0),axis=-1)])
        prob=np.exp(l-l.max(-1,keepdims=True))
        prob/=prob.sum(-1,keepdims=True)
        for i in range(H-1):
            if dag:
                cond={'due':z['due']==i+1,'past_due':z['due']<i+1}
                gt=y
            else:
                pre,gt=z[i:i+2]
                cond={'unreached':gt<0,'new':(pre<0)&(gt>=0),'revised':(pre>=0)&(pre>gt),'held':(pre>=0)&(pre==gt)}
                assert np.all(sum(x.astype(int) for x in cond.values())==1)
            for k,mask in cond.items():
                m=v&mask
                good=p[i]==gt
                later=(p[i+1]==(y if dag else z[i+2]))
                phase[k].append([m.sum(),(m&good).sum(),(m&~good&(p[i]==y)).sum(),(m&~good&later).sum(),
                     (m&~good&later&(p[i]==p[i+1])).sum()])
                if i:
                    for hit in [0,1]:
                        stats[k,hit].extend(step[i,m&(good==hit)])
        # Stable phase. Include H-wrong as its own group. Each node contributes at most once.
        ok=p==y
        start=H-1
        for u in np.flatnonzero(v):
            er=np.flatnonzero(~ok[start:,u])+start
            if not len(er):continue
            t=int(er[0])
            ret=np.flatnonzero(ok[t+1:,u])+t+1
            r=int(ret[0]) if len(ret) else None
            # Fixed horizon for both outcome labels. Hold three full rounds after first return.
            enough=t+8<len(p)
            group=('short_window' if not enough else 'not_by5' if r is None or r>t+5 else
                   'stay3' if ok[r+1:r+4,u].all() else 'relapse3')
            ev.append(dict(**meta,gid=g,u=u,onset=t+1,entry='initial' if t==start else 'later',
                kind=group,y=int(y[u]),wrong=int(p[t,u]),lag=r-t if r is not None else '',
                parents_bad=int((~ok[t,par[u]]).sum()),move=step[t,u],prob_true=prob[t,u,y[u]],
                prev_ok=int(ok[t-1,u]) if t else '',seen=int(y[u] in seen),numeric=int(0<=p[t,u]<(23 if dag else 144)),
                before=step[t-1,u] if t>=2 else '',at_return=step[r,u] if r is not None else '',
                end_right=int(ok[-1,u]),_h=h[t,u],_l=l[t,u]))
    for k,v in phase.items():
        n,hit,early,back,still=np.sum(v,axis=0)
        put('advance',**meta,stage=k,N=n,hit=hit,already_final=early,next_match=back,read_unchanged=still,
            hit_steps=len(stats[k,1]),hit_move=med(stats[k,1]),miss_steps=len(stats[k,0]),miss_move=med(stats[k,0]))
    if ev:
        for key,model in [('_h',ph),('_l',pl)]:
            z=model(np.stack([r.pop(key) for r in ev])).argmax(1)
            for row,pred in zip(ev,z):row[key[1:]+'_decode']=pred
        for row in ev:put('events',**row)
    for entry in ['initial','later']:
        for kind in ['stay3','relapse3','not_by5','short_window']:
            rows=[r for r in ev if r['kind']==kind and r['entry']==entry]
            sub=[r for r in rows if r['seen'] and r['numeric']]
            put('episodes',**meta,entry=entry,kind=kind,N=len(rows),graphs=len(set(r['gid'] for r in rows)),
                final_ok=sum(r['end_right'] for r in rows),any_return=sum(r['lag']!='' for r in rows),
                eligible=len(sub),hidden_true=sum(r['h_decode']==r['y'] for r in sub),
                hidden_wrong=sum(r['h_decode']==r['wrong'] for r in sub),logits_true=sum(r['l_decode']==r['y'] for r in sub),
                confidence=med([r['prob_true'] for r in sub]),move=med([r['move'] for r in sub]),
                return_move=med([r['at_return'] for r in sub if r['at_return']!='']))
    print(split,s,len(ev),flush=True)
for sp in ['DAG','sparse','depth20']:
    for seed in ([42,1234] if sp=='DAG' else [42,1234,7,2024,2025,2026,7777]):process(sp,seed)
flush()
