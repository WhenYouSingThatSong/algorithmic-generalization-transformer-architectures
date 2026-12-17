"""Sampling sensitivity for P4_first. Use all eligible examples and fixed ridge, in chunks."""
from common import *
from geometry import triples
from features import process,masks,features
import gc
def chunks(x):return np.array_split(x,max(1,(len(x)+8191)//8192))
def forecast(a,b,key):
    ma,ya=masks(a)['P4_first']
    mb,yb=masks(b)['P4_first']
    i,j=np.where(ma)[0],np.where(mb)[0]
    y=ya[i]
    for m in ['output','output+local_move','output+h+dh']:
        if len(np.unique(y))==2:
            # Match features.predict but use double precision reductions in two passes.
            tot=0;ss=0
            for k in chunks(i):
                x=features(a,k,m).astype('d')
                tot+=x.sum(0);ss+=np.square(x).sum(0)
            mu=tot/len(i)
            s=np.sqrt(np.maximum(ss/len(i)-mu**2,1e-10))
            gram=0;cross=0;mean=y.mean()
            def normed(z,k):return np.clip((features(z,k,m)-mu)/s,-12,12)
            for k in chunks(i):
                X=normed(a,k)
                gram+=X.T@X;cross+=X.T@(ya[k]-mean)
            w=np.linalg.solve(gram+len(i)*.1*np.eye(len(mu)),cross)
            z=np.concatenate([normed(b,k)@w+mean for k in chunks(j)])
        else:z=np.zeros(len(j))
        score(yb[j],z,b['group'][j],y,**key,event='P4_first',features=m)
for tag in ('depth20','sparse','DAG'):
    for seed in ([42,1234] if tag=='DAG' else [42,1234,7,2024,2025,2026,7777]):
        key=dict(split=tag,seed=seed)
        a=process(triples(tag,seed,old),key)
        b=process(triples(tag,seed,new),key)
        forecast(a,b,key)
        del a,b
        gc.collect()
        print(tag,seed,flush=True)
flush()
