from common85 import *
model,w,z=init('Poly',19,A)
train=capture('Poly',19,32,B,sha(Path('tmp/runs/plan012-runs/c19/poly-11/model.pt')))
rr=np.arange(4,28)
X=train['h'][:,rr-1,rr+1].reshape(-1,256).astype('d')
mu=X.mean(0);sd=X.std(0).clip(min=1.e-5)
X=((X-mu)/sd).clip(-12,12)
Y=np.eye(11)[train['y'][:,rr].reshape(-1)]
b=Y.mean(0)
W=np.linalg.solve(X.T@X+.1*len(X)*np.eye(256),X.T@(Y-b))
seen=set(map(tuple,train['x']))
for name,n,seed in [('old',256,None),('fresh',512,851216),('new',1024,851217)]:
    x=z['x'] if seed is None else np.random.default_rng(seed).integers(1,11,(n,32),dtype=np.int32).astype('int64')
    assert not seen.intersection(map(tuple,x)) and len(set(map(tuple,x)))==n
    seen.update(map(tuple,x))
    y=trace(w,x)
    counts=defaultdict(lambda:np.zeros(3,dtype=int))
    if name!='new':
        saved={int(v['id']):int(v['current']) for v in csv.DictReader((D/('fresh' if name=='fresh' else 'natural_final')/'decode.csv').open()) if v['shift']=='0' and v['place']=='focus'}
    for i in range(0,n,32):
        h,p=roll(model,x[i:i+32],32)
        if name=='old':
            assert np.array_equal(p[:,:31],z['raw'][i:i+32,:31])
        for j,pred in enumerate(p):
            idx=i+j
            yy=y[idx,1:]
            mistakes=np.flatnonzero(pred[:31]!=yy)
            if not len(mistakes):continue
            t=1+int(mistakes[0])
            if not 4<=t<=28 or pred[t-1] in (yy[t-2],yy[t]):continue
            code=((h[j,t-1,t+1].astype('d')-mu)/sd).clip(-12,12)
            hit=int((code@W+b).argmax()==yy[t-1])
            if name!='new':assert saved.pop(idx)==hit
            group='back' if pred[t]==yy[t] else 'not_back'
            counts[group]+=np.array([1,hit,int(t>=25)])
            put('check',data=name,i=idx,t=t,kind=group,hit=hit,true=yy[t-1],read=pred[t-1],next_true=yy[t],next_read=pred[t])
    if name!='new':assert not saved
    print(name,counts,flush=True)
flush()
