from common86 import *
p,pr=dataset()
# Cross the true prefix S with wrong read W. Original multiplier m, different donor multiplier n.
# Never condition the construction on t+1 accuracy or the donor model.
rng=np.random.default_rng(8604)
cases=[]
first=np.where(p[:,:31]!=y[:,1:],np.arange(1,32),32).min(1)
matching=np.random.default_rng(8605)
for j,r in enumerate(r for r in pr if r['kind']=='main'):
    u=int(r['t']);a=int(r['id']);b=int(r['peer'])
    s=y[a,u];wrong=p[a,u-1];m=x[a,u+1]
    reason='kept'
    pool=np.flatnonzero((first>u)&(y[:,u]==s)&(x[:,u+1]==m))
    if not len(pool):reason='no_match'
    elif not (0<s<11 and 0<wrong<11):reason='zero_or_invalid'
    else:
        v=wrong
        for k in range(u,0,-1):v=((v-1)*pow(int(x[a,k]),-1,11))%11
        if v==0:reason='invalid_initial'
    put('eligible',pair=j,reason=reason)
    if reason!='kept':continue
    b=matching.choice(pool)
    assert y[b,u]==s and x[b,u+1]==m and first[b]>u
    assert s!=wrong and 0<v<11 and v!=x[a,0]
    choices=[n for n in range(1,11) if len({(z*k+1)%11 for z in [s,wrong] for k in [m,n]})==4]
    n=rng.choice(choices)
    d=x[a].copy();d[0]=v;d[u+1]=n
    assert (d>0).all() and (d<=10).all()
    cases.append((j,a,b,u,s,wrong,m,n,d))
N=len(cases)
print('eligible',N,flush=True)
def col(k):return np.array([c[k] for c in cases])
col_a=col(1);T=col(3);idx=np.arange(N)
S,W,M,L=[col(k) for k in range(4,8)]
don=col(8)
assert np.array_equal(trace(w,don)[idx,T],W)
def get(X):
    h=[];p=[]
    for k in range(0,N,32):
        q=idx[k:k+32]
        H,P=roll(model,X[q],32)
        h.append(H[np.arange(len(q)),T[q]-1]);p.append(P)
    return np.vstack(h),np.vstack(p)
G,P=get(don)
V=G[idx,T+1].astype('d')
# Fit only dev, rounds 4..27, features in original coordinates. Centered one-hot ridge.
d=np.arange(4,28)
X=dev['h'][:,d-1,d+1].reshape(-1,256).astype('d')
mu=X.mean(0);sd=X.std(0).clip(min=1.e-5);Z=(X-mu)/sd
probes={};bases={}
for k,a,n in [('prefix',dev['y'][:,d],10),('mult',dev['x'][:,d+1],9)]:
    Y=np.eye(11)[a.ravel()];b=Y.mean(0)
    A0=np.linalg.solve(Z.T@Z+.1*len(Z)*np.eye(256),Z.T@(Y-b))/sd[:,None]
    U,sig,_=np.linalg.svd(A0,full_matrices=False)
    assert sig[n-1]>1e-7 and sig[n]<1e-7
    probes[k]=lambda z,A0=A0,b=b:((z-mu)@A0+b).argmax(1)
    bases[k]=U[:,:n]
for k in ['prefix','mult']:
    n=bases[k].shape[1]
    for rep in range(4):
        bases['random_'+k+str(rep)]=np.linalg.qr(rng.standard_normal((256,n)))[0]

# Only original natural events here. Reproduce the exact first intervention before separating pathways.
H,Q=get(x[col_a])
U=H[idx,T+1].astype('d')
def step(h):
    ret=[]
    for j in range(0,N,32):
        q=idx[j:j+32]
        z=capture_round(x[col_a[q]],h[q])
        ret.append(model.final_norm(model.blocks[2](z,None)).numpy())
    return np.vstack(ret)
def forecast(h):
    a=step(h)
    b=step(a)
    return np.stack([model.readout(torch.tensor(z[:,-1])).argmax(-1).numpy() for z in [h,a,b]],1)
orig=step(H)
reference=forecast(orig)
assert np.array_equal(reference,Q[idx[:,None],T[:,None]+np.arange(3)])
saved=readcsv(D/'matched/cases.csv')
for key in ['prefix','mult','full']:
    B0=bases.get(key)
    alt=H.copy()
    alt[idx,T+1]=V if key=='full' else U+((V-U)@B0)@B0.T
    changed=step(alt)
    assert np.array_equal(orig[idx,T],changed[idx,T])
    trial=forecast(changed)
    prior=[r for r in saved if r['role']=='id' and r['mode']==key]
    assert np.array_equal(col(0),[int(r['pair']) for r in prior])
    assert np.array_equal(trial[:,:2],np.array([[int(r['pred']),int(r['next_pred'])] for r in prior]))
    ans={ 'prefix':W*M,'mult':S*L,'full':W*L }[key]
    path=[(ans+1)%11]
    for off in [2,3]:path.append((path[-1]*x[col_a,T+off]+1)%11)
    new=np.stack(path,axis=1);old=y[col_a[:,None],T[:,None]+np.arange(1,4)]
    assert (new!=old).all()
    for mode in ['base','edited','eq_only','ops_only','next_only','keep_next','previous_only','later_only']:
        h=orig.copy()
        if mode=='edited':h=changed.copy()
        if mode=='eq_only':h[:,-1]=changed[:,-1]
        if mode=='ops_only':h[:,:-1]=changed[:,:-1]
        if mode=='next_only':h[idx,T+2]=changed[idx,T+2]
        if mode=='keep_next':
            h=changed.copy();h[idx,T+2]=orig[idx,T+2]
        if mode=='previous_only':h[idx,T+1]=changed[idx,T+1]
        if mode=='later_only':h[idx,T+3]=changed[idx,T+3]
        pred=forecast(h)
        assert np.array_equal(pred[:,0],(trial if mode in ['eq_only','edited','keep_next'] else reference)[:,0])
        hit=pred==new
        for j in idx:
            put('raw',pair=col_a[j],t=T[j],key=key,mode=mode,truth=' '.join(map(str,old[j])),new=' '.join(map(str,new[j])),read=' '.join(map(str,pred[j])))
        for label,m in [('all',np.ones(N,dtype=bool)),('back',reference[:,0]==old[:,0]),('hit1',trial[:,0]==new[:,0]),
                         ('effect2',(trial[:,0]==new[:,0])&(trial[:,1]==new[:,1])&(reference[:,1]!=new[:,1])),
                         ('strict',(trial[:,0]==new[:,0])&(trial[:,1]==new[:,1])&(reference[:,0]==old[:,0])&(reference[:,1]==old[:,1]))]:
            put('paths',key=key,mode=mode,group=label,N=m.sum(),new1=hit[m,0].sum(),new2=hit[m,1].sum(),new3=hit[m,2].sum(),
                old2=(pred[m,1]==old[m,1]).sum(),original_read2=(pred[m,1]==reference[m,1]).sum(),
                changed_read2=(pred[m,1]==trial[m,1]).sum())
flush()
