"""Independently check selected interventions against local reference graphs. No inference."""
import numpy as np
from pathlib import Path
from collections import Counter,defaultdict
import csv,json,sys
loc=Path('../../cross-round-information-contract/tmp/plan014-stage1-wide-cache')
cnt=Counter()
pairs=defaultdict(dict)
for task in ['test_id','sparse','depth20']:
    with np.load(loc/(task+'.npz')) as f:
        base=json.loads(str(f['meta']))['seed_start']
        idx,neighbors,weights=(f[k].astype(int) for k in ('index','neighbors','weights'))
    for r in csv.DictReader(open(sys.argv[1] if len(sys.argv)>1 else 'spot.csv')):
        if r['task']!=task:continue
        g,t,h,u,v,sign=[int(r[k]) for k in 'gid t H u v sign'.split()]
        assert task=='depth20' or not 96<=g-base<128
        a,_,n,s,b,H=idx[g-base,:6]
        assert h==H
        x,w=neighbors[a:a+n],weights[a:a+n]
        def step(d,W):
            m=np.where(W>0,d[x]+W,9999).min(1)
            m[s]=b
            return m
        d=np.full(n,9999);d[s]=b
        clean=[d]
        for _ in range(h+4):clean.append(step(clean[-1],w))
        assert np.array_equal(clean[h],clean[h-1]) and not np.array_equal(clean[h-1],clean[h-2])
        for k,f in zip(['O','Y','Z'],clean[t:t+3]):assert int(r[k])==f[v]
        assert clean[t][u]==int(r['U'])==clean[t][int(r['same'])]==clean[t][int(r['wrong'])]-sign
        for slot,amount in [('a',sign),('b',0)]:
            W=w.copy();W[u,int(r['i'+slot])]+=int(r['d'+slot])
            assert 1<=W[u,int(r['i'+slot])]<=5
            state=d
            for _ in range(t): state=step(state,W)
            assert state[u]==clean[t][u]+amount
        state=clean[t].copy();state[u]+=sign
        state=step(state,w)
        assert state[v]==int(r['one'])!=int(r['Y'])
        assert step(state,w)[v]==int(r['two'])
        if r['role'].startswith('sib'):
            pairs[task,g][r['role']]=r
            assert sign==-1 and r['recent_u']=='1'
            if r['role']=='sibhold': assert int(r['nopt'])>=2
        cnt[task]+=1
for p in pairs.values():
    if len(p)==2:assert all(p['sibhold'][i]==p['sibdown'][i] for i in 'u t sign same wrong ia da ib db'.split())
print(cnt, 'complete pairs',sum(len(p)==2 for p in pairs.values()))
