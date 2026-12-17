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
for tag,k in [('peer',2),('id',1)]:
    ii=col(k)
    assert np.array_equal(y[ii,T],S) and np.array_equal(x[ii,T+1],M)
    H,Q=get(x[ii])
    assert np.array_equal(Q,p[ii])
    U=H[idx,T+1].astype('d')
    diff=V-U
    for mode in ['original','full',*bases]:
        if mode=='original':update=np.zeros_like(diff)
        elif mode=='full':update=diff
        else:
            B0=bases[mode];update=(diff@B0)@B0.T
            if mode.startswith('random'):
                B1=bases[mode[7:-1]]
                update*=np.linalg.norm(diff@B1,axis=1,keepdims=True)/np.linalg.norm(update,axis=1,keepdims=True).clip(min=1.e-12)
        h=H.copy()
        h[idx,T+1]=U+update
        pred=advance(model,x[ii],h,2)
        if mode=='original':assert np.array_equal(pred,Q[idx[:,None],T[:,None]+np.arange(2)])
        A1=probes['prefix'](h[idx,T+1]);A2=probes['mult'](h[idx,T+1])
        expected=np.column_stack([S*M,W*M,S*L,W*L])%11
        expected=(expected+1)%11
        assert np.all(np.diff(np.sort(expected,axis=1),axis=1)>0)
        for j in idx:
            g=expected[j];result=pred[j,0]
            put('cases',pair=cases[j][0],role=tag,mode=mode,i=ii[j],t=T[j],s=S[j],w=W[j],m=M[j],n=L[j],
                initial=don[j,0],old=g[0],prefix=g[1],mult=g[2],both=g[3],pred=result,
                next_pred=pred[j,1],next_m=x[ii[j],T[j]+2],
                back=int(p[col_a[j],T[j]]==g[0]),donor_ok=int(P[j,T[j]]==g[3]),
                read_prefix=A1[j],read_mult=A2[j],norm=np.linalg.norm(update[j]))
for tag in ['peer','id']:
    for label in ['all','back','miss']:
        for mode in dict.fromkeys(r['mode'] for r in tables['cases']):
            rows=[r for r in tables['cases'] if r['role']==tag and r['mode']==mode and (label=='all' or r['back']==(label=='back'))]
            hits={k:sum(r['pred']==r[k] for r in rows) for k in ['old','prefix','mult','both']}
            put('composition',role=tag,group=label,mode=mode,N=len(rows),unique=len(set(r['i'] for r in rows)),**hits,other=len(rows)-sum(hits.values()),
                read_s=sum(r['read_prefix']==r['s'] for r in rows),read_w=sum(r['read_prefix']==r['w'] for r in rows),
                read_m=sum(r['read_mult']==r['m'] for r in rows),read_n=sum(r['read_mult']==r['n'] for r in rows),
                median_norm=med([r['norm'] for r in rows]))
flush()
