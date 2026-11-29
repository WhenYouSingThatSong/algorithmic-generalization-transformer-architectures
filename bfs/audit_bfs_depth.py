"""Read-only, independent shortest-path audit of existing fixed BFS corpora."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch

ROOT=Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/new/runs')


def audit(path):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    b={k:v.numpy() for k,v in saved['data'].items()}
    distances=[]; mismatch=0; reach_mismatch=0; final_mismatch=0; initial_mismatch=0
    count,n=b['s'].shape
    # Vectorized independent directed BFS. Initial source is known, so d=0
    # requires zero expansion rounds (not one assignment round as in DAG).
    for start in range(0,count,256):
        end=min(start+256,count)
        adj=b['adj'][start:end]>0
        seen=b['s'][start:end]>.5
        dist=np.where(seen,0,-1)
        for depth in range(1,n):
            expanded=np.any(adj & seen[:,:,None],axis=1)
            new=expanded & ~seen
            if not new.any(): break
            dist[new]=depth; seen|=new
        d=dist.max(axis=1)
        distances.extend(d.tolist())
        idx=np.arange(start,end); h=b['lengths'][start:end]
        mismatch+=int(np.count_nonzero(h-1 != d))
        reach_mismatch+=int(np.count_nonzero(np.any(seen != (b['final_reach'][start:end]>.5),axis=1)))
        final_mismatch+=int(np.count_nonzero(np.any(b['pi'][h-1,idx] != b['out'][start:end],axis=1)))
        initial_mismatch+=int(np.count_nonzero(np.any(b['pi'][0,idx] != np.arange(n),axis=1)))
        initial_mismatch+=int(np.count_nonzero(np.any(b['reach'][0,idx] != b['s'][start:end],axis=1)))
    d=np.array(distances)
    budget=max(1,int(b['lengths'].max())-1)+1
    result=dict(file=str(path),meta=saved['meta'],count=count,n=n,
        depth_histogram=dict(sorted(Counter(distances).items())),
        mean_depth=float(d.mean()),min_depth=int(d.min()),max_depth=int(d.max()),
        hint_minus_one_mismatches=mismatch,final_reach_mismatches=reach_mismatch,
        final_pi_mismatches=final_mismatch,initial_state_mismatches=initial_mismatch,
        current_dataset_depth_budget=budget,
        extra_rounds_at_depth_budget=dict(sorted(Counter((budget-d).tolist()).items())),
        fixed_budgets=[dict(loops=t,mean_extra=float((t-d).mean()),
            insufficient_graphs=int((d>t).sum())) for t in [n//2,n,2*n]],
        note='Depth counts expansion rounds from already initialized source; zero-depth cases need separate reporting.')
    assert mismatch==reach_mismatch==final_mismatch==initial_mismatch==0,result
    # Counts are deterministic in corpus order; actual training shuffles each
    # epoch, so this is a batch-horizon illustration, not the training history.
    excess=[]
    for i in range(0,count,32):
        ds=d[i:i+32]; excess.extend((max(1,int(ds.max()))-ds).tolist())
    result['illustrative_batch32_extra_mean']=float(np.mean(excess))
    return result


if __name__=='__main__':
    results=[audit(p) for p in sorted((ROOT/'bfs_paper_aligned_data').glob('*.pt'))]
    out=ROOT/'bfs_depth_audit'; out.mkdir(exist_ok=True)
    (out/'depth_statistics.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))
