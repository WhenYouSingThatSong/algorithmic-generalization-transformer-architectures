"""Pre-event comparison conditioned on observed local exposure. No forward passes."""
from pathlib import Path
import hashlib,csv,sys
import numpy as np
root=Path(sys.argv[1])
def med(v):
    return float(np.median(v)) if len(v) else ''
def records():
    for f in sorted((root/'bf_full').glob('BF-*.npz')):
        _,seed,split=f.stem.split('-')
        if split=='test_id':continue
        pools={c:[] for c in ('any','local','count','confidence','return')}
        with np.load(f) as z:
            h,p,adj,w,src,v,y,depth,l=[z[k] for k in ('h','pred','neighbors','weights','src','valid','target','depth','logits')]
            for i,d in enumerate(depth):
                sel=v[i]&~src[i]
                # Index j in the post-H window. No source or padding scored as a target.
                a=p[d-1:d+100,i]
                ok=(a[:,:,1]>0)&(a[:,:,0]==y[d,i])
                ok[:,src[i]]=True
                wrong=((~ok[:,adj[i]])&(w[i]>0)).sum(2)
                step=np.linalg.norm(np.diff(h[d-1:d+100,i],axis=0),axis=-1)
                log=l[d-1:d+100,i]
                top=np.partition(log,-2,axis=-1)
                gap=top[:,:,-1]-top[:,:,-2]
                first=np.where(ok,np.arange(101)[:,None]*0+101,np.arange(101)[:,None]).min(0)
                for u in np.where(sel&(first>=3)&(first<=97))[0]:
                    t=first[u]
                    if not a[t,u,1]: continue
                    # All controls are still right at t. Never require future correctness.
                    active=sel&(first>t)
                    j=t-1
                    exposed=wrong[j,u]>0
                    for k,mask in [('any',active),('local',active&((wrong[j]>0)==exposed)),
                                   ('count',active&(wrong[j]==wrong[j,u])),
                                   ('confidence',active&(wrong[j]==wrong[j,u])&(np.abs(gap[j]-gap[j,u])<=1.0))]:
                        if mask.any():
                            pools[k].append((i,step[j-1,u],med(step[j-1,mask]),exposed,gap[j,u],med(gap[j,mask])))
                    # Current error may already be old; compare at first wrong round only.
                    if ok[t+1,u]:
                        alt=sel&(first==t)&~ok[t+1]&(a[t,:,1]>0)
                        if alt.any():
                            pools['return'].append((i,step[t-1,u],med(step[t-1,alt]),exposed,gap[t,u],med(gap[t,alt])))
        for kind,rows in pools.items():
            z=np.array(rows).reshape(-1,6)
            dif=z[:,1]-z[:,2]
            by=[med(dif[z[:,0]==g]) for g in np.unique(z[:,0])]
            yield dict(seed=seed,split=split,kind=kind,n=len(z),exposed=int(z[:,3].sum()),higher=int((dif>0).sum()),
                       step=med(z[:,1]),control=med(z[:,2]),difference=med(dif),graphs=len(by),positive=sum(b>0 for b in by),
                       graph_median=med(by),margin_gap=med(z[:,4]-z[:,5]))
rows=list(records())
assert len(rows)==70
out=root/'local.csv'
with out.open('x',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    for r in rows:w.writerow({k:round(x,6) if isinstance(x,float) else x for k,x in r.items()})
print(hashlib.sha256(out.read_bytes()).hexdigest())
print(out.read_text(),end='')
