"""Descriptive analysis; one frozen C at a time. All rounds in published tables start at 1."""
import numpy as np
from pathlib import Path
from collections import defaultdict,Counter
import hashlib,json,csv,sys
root=Path(sys.argv[1])
D=defaultdict(list)
def put(name,**row):
    D[name].append({k:round(float(v),6) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def med(x):
    return np.median(x) if len(x) else ''
def norm(h):
    return np.linalg.norm(h,axis=-1)
def cosine(a,b):
    return (a*b).sum(-1)/np.maximum(norm(a)*norm(b),1e-12)
def metrics(h):
    return norm(h),norm(np.diff(h,axis=0,prepend=h[:1])),cosine(h,np.concatenate((h[:1],h[:-1])))
def probs(l):
    z=l-l.max(-1,keepdims=True)
    a=np.exp(z)
    return a/a.sum(-1,keepdims=True)
def at(a,index):
    return np.take_along_axis(a,index[...,None],axis=-1)[...,0]
def entropy(p):
    return -(p*np.log(np.maximum(1e-30,p))).sum(-1)
def get(f):
    meta=json.loads(f.with_suffix('.json').read_text())
    assert sha(f)==meta['sha256']
    put('files',file=f.name,weight=meta['weight'],script=meta['script'],binary=meta['sha256'],source=meta.get('archive',meta.get('cases')),diff=meta['diff'])
    with np.load(f) as z:
        a=dict(z)
    return meta,a
def series(name,group,h,t,y,p,l,extra=None):
    # Trace the observed state using each model's own basis.
    hn,du,cs=metrics(h)
    sim=cosine(h[:,None],h[None])
    u,s,_=np.linalg.svd(h-h.mean(0),full_matrices=False)
    xy=u[:,:2]*s[:2]
    put('projection',case=name,fraction=float((s[:2]**2).sum()/np.maximum(1e-20,(s**2).sum())))
    for j in range(len(h)):
        put('examples',case=name,kind=group,r=t[j],ref=y[j],pred=p[j],p_ref=l[j],norm=hn[j],
            step=du[j] if j else '',cos=cs[j] if j else '',pc1=xy[j,0],pc2=xy[j,1],
            local=extra[j] if extra is not None else '')
        if j<16:put('sample_cos',case=name,r=t[j],cosines=' '.join('%.5f'%x for x in sim[j,:16]))
        put('similarities',case=name,r=t[j],cosines=' '.join('%.5f'%x for x in sim[j]))
def beyond():
    for tag in ('KG','Poly','FSC'):
        for seed in (17,18,19):
            d={'KG':[1,1,1],'Poly':[2,0,0],'FSC':[1,-1,0]}[tag][seed-17]
            for n in ([15,20,32] if tag=='KG' else [15,32]):
                meta,z=get(root/'seq'/f'{tag}-{seed}-{n}.npz')
                P=probs(z['logits'])
                pred=P.argmax(-1)
                y=z['y']
                assert pred.shape==(256,n) and not (pred!=z['reference']).any()
                h=z['h'][:,:,-1]
                size=dict(task=tag,seed=seed,n=n)
                hn,du,cos=[q.T for q in metrics(h.transpose(1,0,2))]
                op=norm(np.diff(z['h'][:,:,1:n],axis=1))
                peaks=z['attention'].reshape(256,n,6,n+1).argmax(-1)
                r=np.arange(4,n-4)
                if n==15:
                    # Exploratory selection; fix one (head, offset) per checkpoint.
                    score,head,lag=max((((peaks[:128,r-1,j]==r+delta).mean()),j,delta)
                                        for j in range(6) for delta in range(-2,3))
                sub=np.arange(128 if n==15 else 0,256)
                pk=peaks[:,:,head]
                track=pk[:,r-1]==r+lag
                ok=pred[:,r-1]==y[:,r+d]
                ends=pred[:,-1]==y[:,-1]
                put('sequence',**size,delta=d,correct=ends.sum(),mid=ok.sum(),total=ok.size,
                    layer=head//2+1,head=head%2+1,lag=lag,fit=score,peak_hit=track[sub].sum(),peak_n=track[sub].size,
                    median_norm=med(hn[:,r-1].ravel()),move=med(du[:,r-1].ravel()),cos=med(cos[:,r-1].ravel()),
                    ops_step=med(op[:,r-2].ravel()),peak_op_step=med(op[sub[:,None],r-2,r+lag-1].ravel()))
                for v in (True,False):
                    ids=np.where(ends==v)[0]
                    if not len(ids): continue
                    for rr in (r, np.arange(n-3,n+1)):
                        idx=np.ix_(ids,rr-1)
                        put('sequence_end',**size,final=int(v),count=len(ids),period='mid' if rr[0]==4 else 'last4',
                            move=med(du[idx].ravel()),cos=med(cos[idx].ravel()),entropy=med(entropy(P[idx]).ravel()),
                            p_final=med(at(P[idx],np.repeat(y[ids,-1:],len(rr),1)).ravel()))
                if n==32 and tag in ('Poly','KG'):
                    events=[]
                    for i in range(len(y)):
                        width=min(n-1,n-1-d)
                        hits=pred[i,:width]==y[i,1+d:n]
                        j=next((a for a,v in enumerate(hits) if not v),width)
                        if j<3 or j>=width-1: continue
                        k=j+1+d
                        if tag=='Poly':
                            if seed!=19 or j>=width-3 or pred[i,j] in (y[i,k-1],y[i,k+1]): continue
                            err=pred[i,j]
                            g='returns' if hits[j+1] else ('follows' if err<11 and (err*z['x'][i,k+1]+1)%11==pred[i,j+1] else 'other')
                            if i==30:
                                series('Poly19_32_30','EQ',h[i],np.arange(1,n+1),np.r_[y[i,1:],y[i,-1]],pred[i],
                                       at(P[i],np.r_[y[i,1:],y[i,-1]]),pk[i])
                        else:
                            g='adjacent' if pred[i,j]==y[i,k-1] else 'other'
                        controls=np.where((pred[:,:j+1]==y[:,1+d:k+1]).all(1)&(y[:,k]!=y[:,k-1]))[0]
                        events.append((i,j,k,g,int(hits[j+1]),controls))
                    for g in sorted({e[3] for e in events}):
                        subset=[e for e in events if e[3]==g]
                        for lag2 in (-1,0,1):
                            vv=[];cc=[]
                            for i,j,k,_,b,ctrl in subset:
                                a=j+lag2;u=k+lag2
                                vv.append([du[i,a],P[i,a,y[i,u]],1+(P[i,a]>P[i,a,y[i,u]]).sum(),
                                           pk[i,a]==a+1+lag,pk[i,a]==a+lag,cos[i,a],int(b)])
                                if len(ctrl):
                                    cc.append([du[i,a],med(du[ctrl,a]),pk[i,a]==a+1+lag,(pk[ctrl,a]==a+1+lag).mean()])
                            v=np.array(vv)
                            c=np.array(cc).reshape(-1,4)
                            put('seq_events',**size,kind=g,relative=lag2,count=len(v),back=int(v[:,6].sum()),
                                move=med(v[:,0]),p_ref=med(v[:,1]),rank=med(v[:,2]),rank2=int((v[:,2]==2).sum()),
                                peak=int(v[:,3].sum()),one_behind=int(v[:,4].sum()),cos=med(v[:,5]),pairs=len(c),
                                paired_move_diff=med(c[:,0]-c[:,1]),paired_peak_diff=(c[:,2]-c[:,3]).mean() if len(c) else '')
                if tag=='KG' and n==20:
                    # Equal adjacent answers cannot identify a progress choice.
                    a=pred[:,3:15]
                    for k in (0,1):
                        m=(a==y[:,4+k:16+k])&(y[:,4:16]!=y[:,5:17])
                        q=(pk[:,3:15]-np.arange(4,16))[m]
                        put('kg',**size,match=k,events=len(q),mode=Counter(q).most_common(1)[0][0] if len(q) else '',
                            slot0=(q==0).sum(),slot1=(q==1).sum(),slot2=(q==2).sum(),other=((q<0)|(q>2)).sum())
def graphs():
    for task in ('BF','DAG'):
        groups=defaultdict(list)
        for f in sorted((root/('bf_full' if task=='BF' else 'dag')).glob('*.npz')):
            meta,z=get(f)
            seed=meta['seed']
            split=meta.get('split','dag')
            names=dict(task=task,seed=seed,split=split)
            if task=='BF':
                drift=np.array(meta['drift'])
                assert meta['exact_cpu_repeat']
                put('replication',seed=seed,split=split,first=int(np.argmax(drift[:,0]>0)) if drift[:,0].any() else '',
                    early_diff=meta['through_H'][0],early_n=meta['through_H'][1],nodes=drift[0,1],
                    h=drift[0,0],h10=drift[10,0],h50=drift[50,0],h100=drift[100,0],graphs100=drift[100,2])
                for i,depth in enumerate(z['depth']):
                    valid=z['valid'][i]
                    src=z['src'][i,valid]
                    y=z['target'][depth,i,valid].astype(int)
                    past=slice(depth-1,depth+100)
                    def sub(k):
                        return z[k][past,i][:,valid]
                    a=sub('pred')
                    pred=np.where(a[:,:,1],a[:,:,0].astype(int),-1)
                    pred[:,src]=y[src]  # source is anchored before reuse
                    probs_ref=at(probs(sub('logits')),np.broadcast_to(y,pred.shape))
                    parents=[[int(u) for u,w in zip(adj,ws) if w>0] for adj,ws in zip(z['neighbors'][i,valid],z['weights'][i,valid])]
                    groups[seed,split].append((int(z['graph'][i]),depth,sub('h'),sub('node'),y,pred,probs_ref,~src,parents,
                                               None,0))
            else:
                # Compare post-DAG behavior only once every node is due. Separately audit all prior opportunities.
                p=z['pred'][:,:,3]
                y=z['y']
                h=z['h']
                L=int(z['due'].max())
                ok=(p==y)&(z['pred'][:,:,:3]==z['labels']).all(2)
                on=np.arange(1,len(p)-1)[:,None]>=z['due']
                correct=ok[:-2]&on
                number=correct&(p[1:-1]!=y)&(p[1:-1]<23)
                assert int(number.sum())==meta['now']
                children=defaultdict(list)
                for v,ps in enumerate(meta['parents']):
                    for u in ps:children[u].append(v)
                edges=agree=was_good=harm=0
                for t,u in zip(*np.where(number)):
                    j=t+1
                    if not np.array_equal(z['pred'][j,u,:3],z['labels'][u]):continue
                    for v in children[u]:
                        if not all(ok[j,w] for w in meta['parents'][v] if w!=u):continue
                        implied=(int(y[v])+int(p[j,u])-int(y[u]))%23
                        edges+=1
                        agree+=int(p[j+1,v]==implied)
                        was_good+=int(ok[j,v])
                        harm+=int(ok[j,v] and p[j+1,v]==implied)
                put('dag_check',seed=seed,file=meta['file'],old=meta['expected'],new=meta['now'],diff=meta['diff'],
                    opp=correct.sum(),non_digit=(correct&(p[1:-1]>=23)).sum(),edges=edges,agree=agree,was_good=was_good,harm=harm)
                idx=slice(L-1,None)
                groups[seed,split].append((meta['file'],L,h[idx],None,y,p[idx],
                   at(probs(z['logits'][idx]),np.broadcast_to(y,p[idx].shape)),z['due']>1,meta['parents'],ok[idx],meta['diff']))
        for (seed,split),batch in groups.items():
            names=dict(task=task,seed=seed,split=split)
            aggregates=defaultdict(list)
            stats=Counter()
            anchors=defaultdict(list)
            seen=set()
            window=defaultdict(list)
            recover=defaultdict(list)
            for gid,depth,h,node,y,p,l,valid,parents,fullok,diff in batch:
                ok=(p==y)
                T=len(ok)
                hn,mv,cs=metrics(h)
                mv2=metrics(node)[1] if node is not None else None
                held=ok.all(0)&valid
                stats.update(nodes=int(valid.sum()),held=int(held.sum()),initial_bad=int((~ok[0]&valid).sum()))
                for a,b in ((1,4),(T-3,T)):
                    for label,mask in [('held',held),('initial_wrong',valid&~ok[0]),('later_wrong',valid&ok[0]&~held)]:
                        if not mask.any():continue
                        ix=np.where(mask)[0]
                        for v in ix:
                            anchors[label,a].append((med(mv[a:b,v]),med(hn[a:b,v]),med(cs[a:b,v]),cosine(h[b-1,v],h[0,v]),
                                                     med(l[a:b,v]),med(mv2[a:b,v]) if node is not None else 0.))
                for v in np.where(valid)[0]:
                    b=ok[:,v]
                    # First loss from initial correct or initial error. No wraparound.
                    if b.all():
                        group='held'
                        t=0;u=0;recur=False
                    else:
                        t=int(np.argmax(~b))
                        back=np.where(b[t+1:])[0]
                        u=t+1+int(back[0]) if len(back) else T
                        recur=bool(u<T and not b[u:].all())
                        group='unreturned' if u==T else ('relapse' if recur else 'returned')
                        stats['initial_'+group if not b[0] else group]+=1
                    if seed==42 and (split in ('dag','sparse','depth20')) and group not in seen and (group=='held' or (3<=t<T-3 and p[t,v]>=0 and (task!='DAG' or p[t,v]<23))):
                        seen.add(group)
                        series(f'{split}_{seed}_{gid}_{v}',group,h[:,v],np.arange(depth,depth+T),[y[v]]*T,p[:,v],l[:,v],
                               np.array([int((~o[parents[v]]).sum()) for o in ok]))
                    if t<T and u<T and u>=3 and u<=T-4:
                        for lag in range(-3,4):
                            k=u+lag
                            if k>0:
                                recover['relapse3' if not b[u+1:u+4].all() else 'stays3',lag].append((mv[k,v],cs[k,v],l[k,v],int(b[k])))
                    if not b[0] or b.all():continue
                    if t<3 or t>T-4:
                        stats['short']+=1
                        continue
                    if p[t,v]<0 or (task=='DAG' and p[t,v]>=23):
                        stats['other']+=1
                        continue
                    c=np.where(valid & ok[:t+1].all(0))[0]
                    if not len(c):
                        stats['no_pair']+=1
                        continue
                    # Same graph, same time. Match prior correctness through t for controls.
                    stats['paired']+=1
                    stats['next']+=int(u==t+1)
                    stats['next3']+=int(b[t+1:t+4].all())
                    stats['within3']+=int(b[t+1:t+4].any())
                    for lag in range(-3,4):
                        j=t+lag
                        if j>0:
                            w=mv[j,v]
                            window[lag].append((w,med(mv[j,c]),w-med(mv[j,c]),cs[j,v],l[j,v],med(l[j,c]),int(b[j])))
                    vals=[mv[t-1,v],mv[t,v],med(mv[t-1,c]),med(mv[t,c]),l[t-1,v],med(l[t-1,c]),
                          mv[t-1,v]-med(mv[t-1,c]),mv[t,v]-med(mv[t,c]),int(not ok[t-1,parents[v]].all()),
                          int(not ok[t,parents[v]].all()),int(mv[t-1,v]>med(mv[t-1,c])),int(mv[t,v]>med(mv[t,c]))]
                    if node is not None:
                        vals.extend([mv2[t-1,v]-med(mv2[t-1,c]),mv2[t,v]-med(mv2[t,c])])
                    for typ in ['all', 'next' if u==t+1 else 'not_next']:
                        aggregates[typ].append(vals)
                    if not diff:aggregates['replicated'].append(vals)
                    if u<T:
                        # Stay-correct controls at identical elapsed time from the same starting point.
                        ctrl=np.where(valid & ok[:u+1].all(0))[0]
                        if not len(ctrl):continue
                        sim=cosine(h[u,v],h[t-1,v])
                        same=med(cosine(h[u,ctrl],h[t-1,ctrl]))
                        for typ in ['all',group]:
                            aggregates['return_'+typ].append([sim,same,sim-same,cosine(h[u,v],h[u-1,v]),
                                                            u-t,mv[u-1,v],mv[u,v],int(sim>cosine(h[u,v],h[u-1,v]))])
            for lag,lst in sorted(window.items()):
                q=np.array(lst)
                put('around',**names,lag=lag,n=len(q),step=med(q[:,0]),control=med(q[:,1]),difference=med(q[:,2]),
                    cosine=med(q[:,3]),p_ref=med(q[:,4]),normal_p=med(q[:,5]),correct=int(q[:,6].sum()))
            for (kind,lag),lst in sorted(recover.items()):
                q=np.array(lst)
                put('recovery',**names,kind=kind,lag=lag,n=len(q),step=med(q[:,0]),cosine=med(q[:,1]),p_ref=med(q[:,2]),correct=int(q[:,3].sum()))
            fields='nodes held initial_bad initial_relapse initial_unreturned initial_returned relapse unreturned returned short other no_pair paired next next3 within3'.split()
            assert stats['nodes']==stats['held']+stats['initial_bad']+sum(stats[k] for k in ('returned','unreturned','relapse'))
            assert sum(stats[k] for k in ('short','other','no_pair','paired'))==stats['nodes']-stats['held']-stats['initial_bad']
            put('behaviors',**names,graphs=len(batch),**{k:stats[k] for k in fields})
            for (kind,a),lst in anchors.items():
                arr=np.array(lst)
                put('normal',**names,kind=kind,period='early' if a==1 else 'late',nodes=len(arr),move=med(arr[:,0]),norm=med(arr[:,1]),
                    cos=med(arr[:,2]),cos_first=med(arr[:,3]),p_true=med(arr[:,4]),readout_move=med(arr[:,5]) if task=='BF' else '')
            for group,lst in aggregates.items():
                arr=np.array(lst)
                if group.startswith('return_'):
                    put('back',**names,kind=group,N=len(arr),pre_cos=med(arr[:,0]),control_cos=med(arr[:,1]),
                        diff=med(arr[:,2]),prev_cos=med(arr[:,3]),lag=med(arr[:,4]),prev_move=med(arr[:,5]),
                        move=med(arr[:,6]),closer=int(arr[:,7].sum()))
                else:
                    put('change',**names,kind=group,N=len(arr),pre=med(arr[:,0]),onset=med(arr[:,1]),
                        normal_pre=med(arr[:,2]),normal_onset=med(arr[:,3]),confidence=med(arr[:,4]),normal_conf=med(arr[:,5]),
                        diff_pre=med(arr[:,6]),diff_onset=med(arr[:,7]),parents_before=int(arr[:,8].sum()),parents_now=int(arr[:,9].sum()),
                        larger_pre=int(arr[:,10].sum()),larger_onset=int(arr[:,11].sum()),
                        node_pre=med(arr[:,12]) if task=='BF' else '',node_onset=med(arr[:,13]) if task=='BF' else '')

beyond()
graphs()
assert len(D['sequence'])==21 and len(D['replication'])==21 and len(D['dag_check'])==48
assert len(D['files'])==90
dest=root/sys.argv[2]
dest.mkdir()
for k,rows in D.items():
    with (dest/(k+'.csv')).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(k,len(rows),sha(dest/(k+'.csv')))

