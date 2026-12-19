"""Historical FR (all 500 for replay; main analysis on extension graphs only)."""
from common import *
from contextlib import ExitStack
pin={(r['split'],int(r['seed']),r['arm']):r for r in csv.DictReader((here/'prior.csv').open())}
assert len(pin)==84
labels=['H','H5','H20','H50','H100']
records=[];summary=[];pairs=[];rounds=[];checks=[];firsts=[];contexts=[]
def total(mask):return int(mask.sum())
def first(x):
    return np.where(x.any(0),x.argmax(0)+1,0)
def at(x,r):return x[r-1,np.arange(len(r))]
def readpaths(task,seed,arm):
    if arm in ('C','D1'):
        key='D' if arm=='D1' else 'C'
        f=Path(f'tmp/plan014-frozen-h100-v1/cases/{key}-{seed}-{task}')
        digest=sources(key,seed)[1]
    else:
        f=Path(f'tmp/plan016-supervision113-v2/runs/{arm}-short-{seed}/{task}')
        digest=pins[f'{arm}-{seed}']
        assert json.loads((f.parent/'evaluated.json').read_text())['checkpoint']==digest
    path=f/'FR.npz'
    assert digest==pin[task,seed,arm]['sha256']
    assert json.loads((f/'done.json').read_text())['files'][path.name]==sha(path)
    return path,digest
def reference(task,L):
    h=max(e.depth for e in L)
    Y=[];X=[];W=[];V=[];G=[];S=[];H=[];b=0
    for e in L:
        n=len(e.neighbors)
        Y.append(e.distance[np.minimum(np.arange(h+1),e.depth)])
        X.append(np.maximum(e.neighbors.astype(int),0)+b);W.append(e.weights)
        V.extend(range(n));G.extend([e.seed]*n);S.append(b+e.source);H.extend([e.depth]*n)
        b+=n
    Y=np.concatenate(Y,1).astype(np.int16);X=np.concatenate(X);W=np.concatenate(W)
    return Y,X,W,np.array(V),np.array(G),np.array(S),np.array(H)
def one(x,X,W,S,y):
    d=np.where(x<0,1000,x)[:,X]
    z=(d+np.where(W==0,1000,W.astype(np.int16))).min(2)
    z[z>=1000]=-1;z[:,S]=y[:,S]
    return z
def run(task,seed,db,pool_all,extend,ref):
    Y,X,W,V,G,S,H=ref
    h=Y.shape[0]-1
    T=np.arange(1,h+1)[:,None]
    target=Y[1:];prev=Y[:-1];yr=Y[-1];N=len(yr)
    valid=np.ones(N,bool);valid[S]=False
    args0=dict(task=task,seed=seed)
    mask=valid&(T<=H)
    anchor=first(target==yr)
    assert np.all(anchor>0) and np.array_equal(one(prev,X,W,S,target),target)
    stage=T>anchor
    hold=mask&(target==prev)&(target>=0)
    due=mask&(prev>=0)&(target<prev)&(target>=0)
    new=mask&(prev<0)&(target>=0)
    assert total(mask)==total(due)+total(new)+total(hold)+total(mask&(target<0))
    blob=dict(gid=G,v=V,H=H,anchor=anchor,eligible=valid,reference=Y)
    P={};A={};Z={};E={};B={};pa={};U={};F={}
    for arm in arms:
        path,digest=readpaths(task,seed,arm)
        predictions=[];counts=np.zeros(5,int);fulln=0
        with np.load(path) as f:
            assert len(f.files)==len(pool_all)==500
            for e in pool_all:
                a=f[str(e.seed)];n=len(e.neighbors);idx=e.depth-1
                assert a.shape==(idx+101,n,3)
                raw=np.where(a[:,:,1]>0,a[:,:,0].astype(np.int16),-1)
                raw[:,e.source]=e.base
                counts+=(raw[idx+np.array([0,5,20,50,100])]==e.distance[-1]).sum(1)-1
                fulln+=n-1
                if e.seed in extend:predictions.append(raw[:h])
        row=dict(split=task,seed=seed,arm=arm,nodes=fulln,**dict(zip(labels,counts)),sha256=digest)
        assert all(str(v)==pin[task,seed,arm][k] for k,v in row.items()),row
        checks.append(dict(**row,fr_sha=sha(path),path=str(path)))
        pred=np.concatenate(predictions,1)
        prior=np.concatenate((Y[:1],pred[:-1]))
        assert np.array_equal(pred[:,S],target[:,S])
        P[arm]=pred;A[arm]=at(pred,anchor)==yr;Z[arm]=at(pred,H)==yr
        U[arm]=prior==prev
        pa[arm]=((prior[:,X]==prev[:,X])|(W==0)).all(2)
        B[arm]=one(prior,X,W,S,target)
        E[arm]=(pred!=target)&mask
        F[arm]=first(E[arm])
        blob[arm]=pred
        blob[arm+'_b1']=B[arm]
        blob[arm+'_parent_ok']=pa[arm]
        assert not ((B[arm]!=target)&mask&pa[arm]).any()
    np.savez_compressed(out/f'{task}-{seed}.npz',**blob)
    common=np.logical_and.reduce([U[a]&pa[a] for a in arms])
    align=np.logical_and.reduce([A[a] for a in arms]);bad0=np.logical_and.reduce([~A[a] for a in arms])
    for arm in arms:
        base=dict(**args0,arm=arm)
        pred=P[arm];prior=np.concatenate((Y[:1],pred[:-1]))
        right=~E[arm];current=U[arm];good=pa[arm];wrong=E[arm]
        danger=(B[arm]!=target)&mask
        caught=danger&(pred==B[arm])
        flip=hold&current;fix=hold&~current
        firstwrong=(T==F[arm])
        recovered=first(mask&right&(T>F[arm])&(F[arm]>0))
        relapse=first(wrong&(T>recovered)&(recovered>0))
        hit=first(wrong&stage)
        exposed=stage&current&danger
        risk=(valid&A[arm])&stage&mask&((T<=hit)|(hit==0))
        exp=first(danger&risk)
        after=first(stage&right&mask&~A[arm])
        later=first(wrong&(T>after)&(after>0))
        stat=dict(n=total(valid),anchor_ok=total(valid&A[arm]),end=total(valid&Z[arm]),
                  lost=total(valid&A[arm]&~Z[arm]),gained=total(valid&~A[arm]&Z[arm]),
                  bothbad=total(valid&~A[arm]&~Z[arm]),ever_wrong=total(F[arm]>0),
                  first_back=total(recovered>0),back_same_truth=total((T==recovered)&(prev==target)),
                  back_only_truth_moved=total((T==recovered)&(prior==pred)),first_relapse=total(relapse>0),
                  first_held_failure=total((hit>0)&A[arm]),ever_exposed_at_risk=total(exp>0),
                  risk_exposures=total(exposed),risk_follow=total(exposed&caught),risk_fail=total(exposed&wrong),
                  first_return_after_anchor=total(after>0),relapse_after_anchor=total(later>0),
                  joint_good=total(align&valid),joint_good_end=total(align&valid&Z[arm]),
                  joint_bad=total(bad0&valid),joint_bad_end=total(bad0&valid&Z[arm]))
        assert stat['end']==stat['anchor_ok']+stat['gained']-stat['lost']
        assert stat['ever_wrong']==total(firstwrong)
        assert stat['first_return_after_anchor']>=stat['gained']
        for name,m in [('new',new),('due',due),('hold',hold),('stable',mask&stage),('ghost_risk',mask&(target<0))]:
            for scope,cond in [('all',m),('own',m&current&good),('common',m&common)]:
                contexts.append(dict(**base,event=name,sample=scope,n=total(cond),correct=total(cond&right),
                   early=total(cond&(prior==target)),first_error=total(cond&firstwrong),danger=total(cond&danger),
                   follow=total(cond&caught),error_clean_parents=total(cond&wrong&good)))
        for label,x in [('first',firstwrong),('keep',flip),('recover',fix),('fixed_keep',flip&stage),('fixed_recover',fix&stage)]:
            firsts.append(dict(**base,event=label,n=total(x),correct=total(x&right),error=total(x&wrong),
                parents_ok=total(x&good),parents_ok_error=total(x&good&wrong),danger=total(x&danger),
                follow=total(x&caught),danger_ok=total(x&danger&right),danger_other=total(x&danger&wrong&~caught)))
        for t in range(h):
            w=mask[t]
            rounds.append(dict(**base,t=t+1,n=total(w),correct=total(w&right[t]),first=total(firstwrong[t]),due=total(due[t]),
                due_ok=total(due[t]&right[t]),new=total(new[t]),new_ok=total(new[t]&right[t]),
                fixed=total(stage[t]&w),fixed_wrong=total(stage[t]&wrong[t])))
        summary.append(dict(**base,**stat))
    for a,b in [('C','D1'),('C','D2'),('C','D3'),('D2','D3'),('D1','D3')]:
        q=dict(**args0,a=a,b=b,n=total(valid))
        for label,m in [('both_ok',A[a]&A[b]),('both_bad',~A[a]&~A[b]),('a_only',A[a]&~A[b]),('b_only',A[b]&~A[a])]:
            q[label]=total(m&valid)
            for name,x in [('a',a),('b',b)]:q[label+'_'+name]=total(m&valid&Z[x])
        start=valid&A[a]&A[b]
        risk_end=first(stage&(E[a]|E[b]))
        risk=stage&mask&start&((risk_end==0)|(T<=risk_end))
        dangers=[risk&(B[x]!=target) for x in (a,b)]
        exposed=first(dangers[0]|dangers[1])
        equal=np.vstack([np.ones(N,bool),(P[a][:-1]==P[b][:-1])[:,X].__or__(W==0).all(2)])
        same=(T==exposed)&equal&dangers[0]&dangers[1]
        q['same_danger']=total(same)
        for side,x,w in zip(['a','b'],[a,b],dangers):
            q[side+'_exposed']=total(w.any(0));q[side+'_err']=total(same&E[x])
            q[side+'_follow']=total(same&(P[x]==B[x]))
        assert sum(q[n+'_b']-q[n+'_a'] for n in ['both_ok','both_bad','a_only','b_only'])==total(valid&Z[b])-total(valid&Z[a])
        pairs.append(q)
for k in tasks:
    L=graphs(args,k)
    J=[e for i,e in enumerate(L) if k=='depth20' or not 96<=i<128]
    idx={e.seed for e in J};ref=reference(k,J)
    for sd in seeds:
        run(k,sd,{},L,idx,ref)
        print('historical',k,sd,summary[-1]['end'],flush=True)
for name,data in [('full500',checks),('summary',summary),('events',firsts),('paired',pairs),('rounds',rounds),('contexts',contexts)]:save(name+'.csv',data)
print('verified',len(checks),flush=True)
