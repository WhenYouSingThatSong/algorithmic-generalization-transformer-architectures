"""In unchanged-true-value rounds, separate newly introduced vs inherited errors."""
from shared import *
for sp in ['sparse','depth20']:
    for s in (42,1234,7,2024,2025,2026,7777):
        m,z=read(D/'bf_full'/f'BF-{s}-{sp}.npz','pred target reached depth valid src h')
        q=z['pred'];p=np.where(q[:,:,:,1]>0,q[:,:,:,0].astype(int),-1)
        gt=np.where(z['reached'],z['target'],-1).astype(int)
        # t is one-based, 2 <= t < H. Index t-1 in predictions, t in target.
        t=np.arange(2,len(gt))
        active=(t[:,None,None]<z['depth'][None,:,None])&z['valid']&~z['src']
        held=active&(gt[t]==gt[t-1])&(gt[t]>=0)
        good=p[t-1]==gt[t]
        prev=p[t-2]==gt[t-1]
        step=np.linalg.norm(z['h'][t-1]-z['h'][t-2],axis=-1)
        for was in [0,1]:
            sub=held&(prev==was)
            a=sub&good
            b=sub&~good
            put('held',split=sp,seed=s,prior_correct=was,N=sub.sum(),correct=a.sum(),wrong=b.sum(),
                step_now_correct=med(step[a]),step_now_wrong=med(step[b]),
                wrong_graphs=b.any(axis=(0,2)).sum())
flush()
