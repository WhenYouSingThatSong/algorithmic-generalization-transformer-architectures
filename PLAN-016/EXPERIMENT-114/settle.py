"""Post hoc re-tabulation of existing GPU FR traces only. No new model forward."""
from fixed import *
from stage1_data import CachedGraphs
from collections import Counter,defaultdict
import csv,numpy as np
arms=['C','D1','D3']
rows=[]
for sp in ('sparse','depth20'):
    data=CachedGraphs(ROOT/'plan014-stage1-wide-cache',sp,wide=True)
    assert data.meta['payload_sha256']==SPEC['payloads'][sp] and len(data)==500
    for sd in SEEDS:
        db=[]
        for a in arms:
            path=(HIST/f'cases/{a[0]}-{sd}-{sp}' if a!='D3' else ROOT/f'plan016-supervision113-v2/runs/D3-short-{sd}/{sp}')
            r=json.loads((path/'done.json').read_text())
            assert sha(path/'FR.npz')==r['files']['FR.npz']
            db.append(np.load(path/'FR.npz'))
        counts=defaultdict(Counter)
        for i in range(500):
            e=data[i]
            gt=e.distance[1:e.depth+1].astype(int)
            assert (gt[-1]==gt[-2]).all() and (gt[-1]>=0).all()
            t=np.argmax(gt==gt[-1],axis=0)
            assert (t<e.depth-1).all()
            late=np.arange(e.depth)[:,None]>=t
            assert np.all((gt==gt[-1])==late)
            ys=np.stack([x[str(e.seed)][:e.depth,:,:2] for x in db])
            ok=(ys[:,:, :,1]>0)&(ys[:,:,:,0]==gt[-1])
            first=ok[:,t,np.arange(len(t))]
            for group,mask in [('all',np.ones_like(t,bool)),('wrong',~first.any(0)),('right',first.all(0)),
                               ('mixed',first.any(0)&~first.all(0))]:
                mask=mask & (np.arange(len(t))!=e.source)
                for j,a in enumerate(arms):
                    passed=(ok[j]&late).any(0)
                    counts[group,a].update(n=int(mask.sum()),initial=int(first[j,mask].sum()),
                        end=int(ok[j,-1,mask].sum()),ever=int(passed[mask].sum()),
                        relapsed=int((mask&passed&~ok[j,-1]).sum()),
                        always=int((mask&(ok[j]|~late).all(0)).sum()))
        for x in db:x.close()
        for (group,a),r in counts.items():
            assert r['end']+r['relapsed']==r['ever']
            if group=='wrong':assert r['initial']==0
            if group=='right':assert r['initial']==r['n']
            if group=='all':
                for k,v in r.items():
                    assert v==sum(counts[g,a][k] for g in ['right','wrong','mixed'])
            rows.append(dict(split=sp,seed=sd,group=group,arm=a,**r))
        print(sp,sd,counts['wrong','C']['n'],flush=True)
with (Q/'settled.csv').open('x',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
