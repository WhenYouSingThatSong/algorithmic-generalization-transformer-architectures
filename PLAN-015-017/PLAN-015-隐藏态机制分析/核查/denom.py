"""Use reference graphs to reconstruct eligible probe and lens denominators. Does not call a model."""
from prior import *
import numpy as np
import json
base=Path('../../cross-round-information-contract/tmp/plan014-stage1-wide-cache')
def get_graphs(task):
    with np.load(base/(task+'.npz')) as f:
        idx,dist=f['index'].astype(int),f['distance'].astype(int)
        start=json.loads(str(f['meta']))['seed_start']
        for i,(_,offset,n,s,b,h,*_) in enumerate(idx):
            g=start+i
            if (task,g) not in groups:continue
            assert groups[task,g]==(n-1,h)
            y=dist[offset:offset+(h+1)*n].reshape(h+1,n)
            yield g,n,s,h,y
def sample(task):
    c=Counter()
    for g,n,s,h,y in get_graphs(task):
        ext=12 if task=='sparse' else 4
        t=np.arange(1,h+ext+1)[:,None]
        v=np.arange(n)[None,:]
        ok=(v!=s)&(y[np.minimum(t,h),v]>=0)
        c['lens']+=(n-1)*(h+ext)
        c['graphs']+=1
        if g%5==0:
            c['test']+=int(ok.sum())
            c['gtest']+=1
        else:
            used=ok&((31*g+13*v+17*t)%(16 if task=='depth20' else 4)==0)
            c['fit']+=int(used.sum())
            c['gfit']+=int(used.any())
    return c
if __name__=='__main__':
    with open('expected.csv','w',newline='') as f:
        for task in ('test_id','sparse','depth20'):
            c=sample(task);print(task,c)
            if task=='test_id':
                writer=csv.DictWriter(f,fieldnames=['task',*sorted(c)]);writer.writeheader()
            writer.writerow(dict(task=task,**c))
