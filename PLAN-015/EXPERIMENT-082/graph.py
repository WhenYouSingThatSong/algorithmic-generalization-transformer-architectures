from geometry import triples,geometry
from features import process,predict
from common import *
import gc
def dag_rows(cases,key):
    X=[];Y=[];L=[];E=[]
    for gid,_,h,l,p,y,v,parents,rr,due,start in cases:
        for child,par in enumerate(parents):
            if not par:continue
            idx=np.arange(1,len(h)-1,4)
            X.extend(h[idx,child])
            L.extend(l[idx,child])
            Y.extend([y[par[0]]]*len(idx))
            for t in range(1,len(p)-1):
                if p[t,child]!=y[child]:continue
                bad=[u for u in par if 0<=p[t,u]<23 and p[t,u]!=y[u]]
                if len(bad)!=1:continue
                u=bad[0]
                if not all(p[t,w]==y[w] for w in par if w!=u):continue
                E.append((gid,t,child,u,int(p[t+1,child]==(y[child]+p[t,u]-y[u])%23),
                         norm(h[t,child]-h[t-1,child]),norm(h[t+1,child]-h[t,child]),int(p[t+1,u]==y[u])))
    return list(map(np.array,(X,Y,L))),E
def dag(tr,te,key):
    a,_=dag_rows(tr,key);b,e=dag_rows(te,key)
    for i,name in [(0,'h'),(2,'logits')]:
        z=ridge(a[i],one(a[1],23),b[i]).argmax(-1)
        put('parent',**key,feature=name,N=len(z),first_parent=(z==b[1]).sum(),majority=(b[1]==np.bincount(a[1]).argmax()).sum(),
            edges=len(e),graphs=len(set(x[0] for x in e)),agree=sum(x[4] for x in e),parent_back=sum(x[-1] for x in e),
            child_step=med([x[5] for x in e]),child_next=med([x[6] for x in e]))
for tag in ('DAG','sparse','depth20'):
    for seed in ([42,1234] if tag=='DAG' else [42,1234,7,2024,2025,2026,7777]):
        key=dict(split=tag,seed=seed)
        a=list(triples(tag,seed,old))
        b=list(triples(tag,seed,new))
        assert len(a)==len(b)==(24 if tag=='DAG' else 32)
        assert not {row[0] for row in a}&{row[0] for row in b}
        assert len({row[1] for row in a+b})==1
        if tag=='DAG':dag(a,b,key)
        geometry(b,key)
        tr=process(a,key)
        te=process(b,key)
        del a,b
        predict(tr,te,key)
        del tr,te
        gc.collect()
        print(tag,seed,flush=True)
flush()
