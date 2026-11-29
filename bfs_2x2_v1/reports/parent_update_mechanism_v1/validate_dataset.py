"""Independent second verifier for graph distances and matched state semantics."""
from pathlib import Path
import json,hashlib
import numpy as np
from scipy.sparse.csgraph import shortest_path
ROOT=Path(__file__).resolve().parent
seen=set();rows=[]
for p in sorted((ROOT/'data').glob('*.npz')):
    with np.load(p) as z:d={k:z[k] for k in z.files}
    count=len(d['target']);n=d['adj'].shape[-1]
    for i in range(count):
        s=int(d['source'][i]);t=int(d['target'][i]);dist=d['distance'][i]
        for key in ['adj','counterfactual','placebo']:
            a=d[key][i];dd=shortest_path(a.astype(float),directed=False,unweighted=True,indices=s);dd=np.where(np.isfinite(dd),dd,-1).astype(int);assert np.array_equal(dd,dist)
            h=hashlib.sha256(np.packbits(a).tobytes()+s.to_bytes(4,'little')).hexdigest();assert h not in seen;seen.add(h)
        for key,valid in [('canonical',True),('alternative',True),('invalid_distance',False),('invalid_nonedge',False)]:
            par=int(d[key][i,t] if key=='canonical' else d[key][i]);isvalid=bool(d['adj'][i,t,par] and dist[par]+1==dist[t]);assert isvalid==valid
        alt=d['alternative'][i];assert not d['counterfactual'][i,t,alt] and d['placebo'][i,t,alt]
        assert np.count_nonzero(d['adj'][i]!=d['counterfactual'][i])==2
        assert np.count_nonzero(d['adj'][i]!=d['placebo'][i])==2
    rows.append(dict(file=p.name,graphs=count,n=n,second_verifier='scipy shortest_path unweighted undirected',all_checks_pass=True))
(ROOT/'SECOND_VERIFIER_CHECKS.json').write_text(json.dumps(rows,indent=2));print('SECOND_VERIFIER_PASSED',sum(r['graphs'] for r in rows),'graph families',len(seen),'graph variants')
