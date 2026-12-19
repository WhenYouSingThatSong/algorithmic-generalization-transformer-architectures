"""Exact baselines on reference (not learned) integer states, no checkpoints."""
from pathlib import Path
from types import SimpleNamespace
import csv,sys,hashlib
import numpy as np
sys.path.insert(0,'PLAN-014')
from frozen_long import graphs
from simulator import Graph,clean_trace,dijkstra,step
from dataclasses import replace
from collections import defaultdict
root=Path(sys.argv[1])
f=root.parent/'replay.py'
assert hashlib.sha256(f.read_bytes()).hexdigest()=='1ed330c760f3c70155dcb667325da53196de1f808bff44e269d2006fcf146b99'
src=f.read_text()
exec(src[src.index('def choices('):src.index('def decision(')])
lookup={}
pools={k:graphs(SimpleNamespace(data=Path('tmp')),k)[96:128] for k in ('test_id','sparse')}
for split,pool in pools.items():
    for ex in pool:
        for hop in [2,3]:
            e=choices(ex,hop)
            if e is None:continue
            for left in [0,1]:
                u,v=e['u'],e['v']
                y,z=e['Y'][left],e['Y'][1-left]
                mix=y.copy()
                mix[u]=z[u]
                results=[]
                for x in (e['ex'][left],e['ex'][1-left]):
                    g=Graph(len(x.neighbors),int(x.source),int(x.base),tuple((int(a),j,int(w)) for j in range(len(x.neighbors)) for a,w in zip(x.neighbors[j],x.weights[j]) if w))
                    ref=tuple(map(int,mix))
                    one=step(g,ref,'bellman')
                    two=step(g,one,'bellman')
                    results.append((one[v],two[v]))
                assert tuple(rr[0] for rr in results)==(z[v],z[v])
                lookup[split+str(hop),ex.seed,left]=((y[v],z[v]),tuple(rr[1] for rr in results))
def shared(file,fields):
    g=defaultdict(list)
    with (root/file).open() as fp:
        for r in csv.DictReader(fp):
            g[(r['task'],*[int(r[k]) for k in fields])].append(r)
    for k,rows in g.items():
        if len(rows)==5 and all(int(r.get('eligible',1)) and r.get('normal')==r.get('old',None) and r.get('normal2')==r.get('new',None) for r in rows):
            yield k,rows
for task in ('test_id2','sparse2','test_id3','sparse3'):
    tests=[]
    for (tag,s,gid,left),rows in shared('events.csv',['seed','gid','left']):
        if tag!=task:continue
        ref,expected=lookup[tag,gid,left]
        assert all((int(r['old']),int(r['new']))==ref for r in rows)
        d=next(r for r in rows if r['arm']=='D1')
        tests.append([ref==expected,expected==(ref[0],ref[0]),expected==(ref[1],ref[1]),(int(d['hold']),int(d['fix']))==expected])
    print(task,'N both keep follow D1_match',len(tests),*np.sum(tests,0))
# For clean genuine updates, a second reference step gives d[t+1], not always the target d[t].
g=defaultdict(list)
with (root/'updates.csv').open() as fp:
    for r in csv.DictReader(fp):
        g[(r['task'],*[int(r[k]) for k in ['seed','gid','v','t']])].append(r)
for split,pool in pools.items():
    tab={e.seed:e for e in pool}
    q=[]
    for (s,seed,gid,v,t),rows in g.items():
        if s!=split or len(rows)!=5:continue
        tr=tab[gid].distance
        new=tr[t,v]
        assert all(int(r['new'])==new for r in rows)
        if tr[t+1,v]!=new:q.append([int(next(r['pred'] for r in rows if r['arm']==a))==new for a in ['C','TF-C','D1','D2','D3']])
    print(split,'further revision: N then #matching current reference (C TF-C D1 D2 D3)',len(q),*np.sum(q,0))
