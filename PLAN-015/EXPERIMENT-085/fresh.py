"""Poly 19: paired probes of original mistakes. A patch never feeds another patch."""
from common85 import *
def fit(x,y):
    mu=x.mean(0,dtype='d');sd=np.maximum(x.std(0,dtype='d'),1.e-5)
    X=np.clip((x-mu)/sd,-12,12)
    b=y.mean(0,dtype='d')
    w=np.linalg.solve(X.T@X+len(x)*.1*np.eye(X.shape[1]),X.T@(y-b))
    return lambda z: np.clip((z-mu)/sd,-12,12)@w+b

model,w,z=init('Poly',19,A)
train=capture('Poly',19,32,B,sha(Path('tmp/runs/plan012-runs/c19/poly-11/model.pt')))
assert not set(map(tuple,z['x']))&set(map(tuple,train['x']))
# 512 new questions, previously unseen by our evaluation. PAL nonexhaustive sampling rule.
rng0=np.random.default_rng(851216)
newx=rng0.integers(1,11,size=(512,32),dtype=np.int32).astype(np.int64)
assert len(set(map(tuple,newx)))==512 and not set(map(tuple,newx))&(set(map(tuple,z['x']))|set(map(tuple,train['x'])))
hh,pp=roll(model,newx,32)
z=dict(x=newx,y=trace(w,newx),h=hh,raw=pp)
v=[]
for i,(x,y,p) in enumerate(zip(z['x'],z['y'],z['raw'])):
    bad=np.where(p[:31]!=y[1:])[0]
    if not len(bad):continue
    t=int(bad[0]+1)
    if not 4<=t<=28 or p[t-1] in [y[t-1],y[t+1]]:continue
    k='back' if p[t]==y[t+1] else ('follows' if p[t-1]<11 and (p[t-1]*x[t+1]+1)%11==p[t] else 'other')
    v.append((i,t,k))
print('new',len(v),flush=True)
assert all(z['raw'][i,t-1]<11 for i,t,k in v)
# Create two *different* initial prefixes ending with the same two operations and same suffix.
# Solve for initial state so value at t is T (true), W (native wrong), U (third answer), independently.
idx=np.array([i for i,t,k in v]);ts=np.array([t for i,t,k in v]);b=np.arange(len(idx))
x,y,p,h=[z[k][idx] for k in ['x','y','raw','h']]
true=y[b,ts];wrong=p[b,ts-1];third=(wrong+1+(true==(wrong+1)%11))%11
assert np.all((third!=true)&(third!=wrong))
rng=np.random.default_rng(8522)
# All three roles share every operation, including the altered prefix. Reject only by input validity.
X=np.stack([x.copy() for _ in range(3)])
goals=np.stack([true,wrong,third])
for i,t in enumerate(ts):
    for attempt in range(5000):
        ops=train['x'][rng.integers(256),1:t-1]
        if np.array_equal(ops,x[i,1:t-1]):continue
        X[:,i,1:t-1]=ops
        u=goals[:,i].copy()
        for k in range(t,0,-1):u=((u-1)*pow(int(X[0,i,k]),-1,11))%11
        if np.all(u>0):
            X[:,i,0]=u
            break
    else:raise ValueError(('no legal prefix',i,t))
assert (X>=1).all() and (X<=10).all()
sets={'orig':(x,y,p,h)}
for j,role in enumerate('TWU'):
    Y=trace(w,X[j])
    assert np.all(Y[b,ts]==goals[j])
    H,P=roll(model,X[j],32)
    sets[role]=(X[j],Y,P,H)
    for i in range(len(v)):
        put('inputs',id=idx[i],t=ts[i],role=role,tokens=' '.join(map(str,X[j,i])))
for role,(xx,yy,pp,hh) in sets.items():
    assert np.all(xx[b,ts-1]==x[b,ts-1]) and np.all(xx[b,ts+1]==x[b,ts+1])
for shift in [-1,0]:
    rr=ts+shift
    # Predict next t or t+1. Keep an output-independent random early position, adjacent positions and EQ.
    H={key:ss[3][b,rr-1] for key,ss in sets.items()}
    for role,(xx,yy,pp,hh) in sets.items():
        assert np.array_equal(advance(model,xx,H[role],2),pp[b[:,None],rr[:,None]+np.arange(2)])
    pos={'focus':rr+1,'eq':np.full_like(rr,32),'left':rr,'right':rr+2,'early':np.ones_like(rr)}
    # For a normally aligned T receiver use the same W donor and its paired controls.
    for slot,j in pos.items():
        for recv in ['orig','T']:
            a=H[recv].copy()
            a[b,j]=H['W'][b,j]
            pr=advance(model,sets[recv][0],a,2)
            for n,(i,t,k) in enumerate(v):
                u=rr[n]
                tok=all(np.array_equal(sets[c][2][n,t-2:t+1],sets[c][1][n,t-1:t+2]) for c in ['T','W'])
                put('baseline',id=i,t=t,kind=k,shift=shift,place=slot,recv=recv,aligned=int(tok),
                    true_hit=int(pr[n,0]==y[n,u+1]),wrong_hit=int(pr[n,0]==sets['W'][1][n,u+1]),
                    second_true=int(pr[n,1]==y[n,u+2]))
    # Offline probe on 32 dev. Window in training 4..27, record out-of-window rows too.
    for name,j in pos.items():
        if name not in ['focus','eq']:continue
        ro=np.arange(4,28);col=ro+1 if name=='focus' else np.full_like(ro,32)
        X=train['h'][:,ro-1,col].reshape(-1,256)
        Y=np.hstack([np.eye(11)[field[:,ro+d].ravel()] for field,d in [(train['y'],0),(train['y'],1),(train['x'],1)]])
        pr=fit(X,Y)(H['orig'][b,j]).reshape(len(b),3,11).argmax(-1)
        for n,(i,t,k) in enumerate(v):
            put('decode',id=i,t=t,kind=k,shift=shift,place=name,current=int(pr[n,0]==y[n,rr[n]]),
                upcoming=int(pr[n,1]==y[n,rr[n]+1]),multiply=int(pr[n,2]==x[n,rr[n]+1]),
                actual=int(pr[n,1]==p[n,rr[n]]),past_error=int(pr[n,0]==wrong[n]))
    # Donor into original case and original into third case. T and W onto U are paired reference controls.
    paths=[('orig',k) for k in ['orig','T','W','U']]+[('U',k) for k in ['orig','T','W','U']]
    for recv,don in paths:
        X,Y,P,_=sets[recv]
        for name,j in pos.items():
            a=H[recv].copy()
            a[b,j]=H[don][b,j]
            pred=advance(model,X,a,2)
            if recv==don:assert np.array_equal(pred,P[b[:,None],rr[:,None]+np.arange(2)])
            for n,(i,t,k) in enumerate(v):
                al=[int(np.array_equal(sets[c][2][n,t-2:t+1],sets[c][1][n,t-1:t+2])) for c in ['T','W','U']]
                u=rr[n]
                put('trials',id=i,t=t,kind=k,shift=shift,recv=recv,don=don,place=name,
                    true=int(true[n]),wrong=int(wrong[n]),third=int(third[n]),follow=int(p[n,t]),
                    T_ok=al[0],W_ok=al[1],U_ok=al[2],T=sets['T'][1][n,u+1],W=sets['W'][1][n,u+1],
                    U=sets['U'][1][n,u+1],pred=pred[n,0],second=pred[n,1],second_true=y[n,u+2],
                    unchanged=int(pred[n,0]==P[n,u]))
for shift in [-1,0]:
    for role in ('orig','T'):
        for place in ('focus','left','right','eq','early'):
            for kind in ['back','other','follows']:
                z0=[r for r in tables['baseline'] if r['recv']==role and r['shift']==shift and r['kind']==kind and r['place']==place and r['aligned']]
                put('paired',shift=shift,recv=role,place=place,kind=kind,N=len(z0),true_hit=sum(r['true_hit'] for r in z0),
                    wrong_hit=sum(r['wrong_hit'] for r in z0),second_true=sum(r['second_true'] for r in z0))
print('replays OK')
for shift in (-1,0):
    for kind in ('all','back','other','follows'):
        for target in ('focus','left','right','eq','early'):
            base=[r for r in tables['trials'] if r['shift']==shift and r['place']==target and (kind=='all' or r['kind']==kind)]
            for recv,don in [('orig','T'),('orig','W'),('U','orig'),('U','T'),('U','W')]:
                rows=[r for r in base if r['recv']==recv and r['don']==don]
                for label in ('all','aligned'):
                    mask=[r for r in rows if label=='all' or (r['T_ok'] if recv=='orig' and don=='T' else r['W_ok'] if recv=='orig' else r['T_ok']*r['W_ok']*r['U_ok'])]
                    put('natural',shift=shift,kind=kind,place=target,recv=recv,don=don,subset=label,N=len(mask),
                        T=sum(r['pred']==r['T'] for r in mask),W=sum(r['pred']==r['W'] for r in mask),U=sum(r['pred']==r['U'] for r in mask),
                        unchanged=sum(r['unchanged'] for r in mask),second_true=sum(r['second']==r['second_true'] for r in mask))
flush()
