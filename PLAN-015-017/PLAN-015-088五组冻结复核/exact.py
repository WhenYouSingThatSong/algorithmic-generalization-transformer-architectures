"""Frozen replay of the exact inputs to PLAN-015/088. No new interventions.
From repository root: python -B tmp/plan015-review088-v1/exact.py tmp/plan015-review088-v1/exact01
"""
from pathlib import Path
import hashlib
here=Path(__file__).parent
source=(here/'replay.py').read_bytes()
assert hashlib.sha256(source).hexdigest()=='1ed330c760f3c70155dcb667325da53196de1f808bff44e269d2006fcf146b99'
exec(source.decode().split('def paired(')[0])
from simulator import step
base=here/'run01'
assert sha(base/'events.csv')=='dccb5769105e85e7b37738149bc3e70bed9fffc576686d465d8608a8e4736a5b'
assert sha(base/'updates.csv')=='855d429515d90f3ff5f2efcf9d0e91cb53ec932252ce0c85ef3fab168d272358'
def rows(f):
    with f.open() as stream:return list(csv.DictReader(stream))
events={(r['arm'],int(r['seed']),r['task'],int(r['gid']),int(r['left'])):r for r in rows(base/'events.csv')}
updates={(r['arm'],int(r['seed']),r['task'],int(r['gid']),int(r['t']),int(r['v'])):r for r in rows(base/'updates.csv')}
assert len(events)==7420 and len(updates)==19092
def graph(e):
    return Graph(len(e.neighbors),int(e.source),int(e.base),
        tuple((int(i),j,int(w)) for j in range(len(e.neighbors)) for i,w in zip(e.neighbors[j],e.weights[j]) if w))
def hard(g,a):
    return tuple(g.base if j==g.source else None if int(a[j])<0 else int(a[j]) for j in range(g.n))
def enc(d):return -1 if d is None else int(d)
def calc(g,start):
    b=step(g,start,'bellman')
    c=step(g,b,'bellman')
    # Independent incoming-edge check; anchor the source even with incoming edges.
    for x,y in [(start,b),(b,c)]:
        z=[None]*g.n
        for i,j,w in g.edges:
            if x[i] is not None and (z[j] is None or x[i]+w<z[j]):z[j]=x[i]+w
        z[g.source]=g.base
        assert tuple(z)==y
    return b,c

def trace(M,examples,n):
    x=collate(examples).inputs
    layout=M._layout(x)
    state=M.initial_state(x)
    hist=[None]
    for t in range(n):
        z=M._step(x,state,layout)
        state=z.state
        hist.append(decision(z).numpy())
    return hist
pools={k:graphs(args,k)[96:128] for k in ('test_id','sparse')}
sets={(k,h):[q for e in pool if (q:=choices(e,h))] for k,pool in pools.items() for h in (2,3)}
def match(M,sd,split,hop,items):
    tag=split+str(hop)
    hist=trace(M,[x for e in items for x in e['ex']],max(e['T'] for e in items)+1)
    for i,e in enumerate(items):
        v,u,t=e['v'],e['u'],e['T']
        gg=list(map(graph,e['ex']))
        for left in (0,1):
            rr=events.pop((arm,sd,tag,e['gid'],left))
            l,r=2*i+left,2*i+1-left
            assert [int(rr[k]) for k in ('t','u','v','normal','normal2')]==[t,u,v,hist[t+1][l,v],hist[t+1][r,v]]
            clear=all(hist[t][2*i+j,a]==e['Y'][j][a] for j in (0,1) for a in e['need'] if a!=gg[j].source)
            assert clear==bool(int(rr['eligible']))
            x=hist[t][l].copy()
            x[u]=hist[t][r,u]
            ref=e['Y'][left].copy()
            ref[u]=e['Y'][1-left][u]
            old,new=map(int,(rr['old'],rr['new']))
            for side,j in enumerate([left,1-left]):
                g=gg[j]
                a=hard(g,x)
                b,c=calc(g,a)
                rb,rc=calc(g,hard(g,ref))
                assert rb[v]==new
                assert rc[v]==(new if hop==2 and side else old)
                if clear:assert a[v]==old and b[v]==new
                p=e['fr']
                put('mixed',seed=sd,task=tag,gid=e['gid'],left=left,side=side,v=v,u=u,t=t,p=p,
                    base=g.base,source=g.source,edge=next(w for k,w in g.incoming[e['to']] if k==p),
                    wuv=next(w for k,w in g.incoming[v] if k==u),dp=enc(a[p]),du=enc(a[u]),u1=enc(b[u]),
                    eligible=int(clear),clean=int(int(rr['normal'])==old and int(rr['normal2'])==new),
                    old=old,new=new,target=int(e['Y'][j][v]),O=enc(a[v]),B1=enc(b[v]),B2=enc(c[v]),
                    R1=enc(rb[v]),R2=enc(rc[v]),M=int(rr['hold' if not side else 'fix']),
                    M2=int(rr['hold2' if not side else 'fix2']))
def normal(M,sd,split,pool):
    hist=trace(M,pool,max(e.depth for e in pool))
    for i,e in enumerate(pool):
        g=graph(e)
        # Only t>=2 uses a previous model output. t=H has R2=R1.
        for t in range(2,e.depth+1):
            a=hard(g,hist[t-1][i])
            b,c=calc(g,a)
            prev=hard(g,e.distance[t-1])
            rb,rc=calc(g,prev)
            assert rb==hard(g,e.distance[t])
            assert rc==hard(g,e.distance[min(t+1,e.depth)])
            for v in range(g.n):
                if v==g.source:continue
                y=int(hist[t][i,v])
                sel=int(prev[v] is not None and rb[v] is not None and rb[v]<prev[v] and a[v]==prev[v] and all(a[j]==prev[j] for j,w in g.incoming[v]))
                key=(arm,sd,split,int(e.seed),t,v)
                if sel:
                    rec=updates.pop(key)
                    assert [int(rec[k]) for k in ('pred','old','new')]==[y,a[v],rb[v]]
                    assert b[v]==rb[v]
                put('progress',seed=sd,task=split,gid=e.seed,t=t,v=v,H=e.depth,selected=sel,
                    O=enc(a[v]),B1=enc(b[v]),B2=enc(c[v]),M=y,R0=enc(prev[v]),R1=enc(rb[v]),R2=enc(rc[v]))
for arm in ['C','TF-C','D1','D2','D3']:
    for sd in [7,42,1234,2024,2025,2026,7777]:
        M=model(arm,sd)
        for k,pool in pools.items():
            normal(M,sd,k,pool)
            for h in [2,3]:match(M,sd,k,h,sets[k,h])
        print(arm,sd,flush=True)
assert not events and not updates
for name,tab in tables.items():
    f=out/(name+'.csv')
    with f.open('x',newline='') as st:
        w=csv.DictWriter(st,fieldnames=list(tab[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(tab)
    print(name,len(tab),sha(f),flush=True)
assert sha(out/'weights.csv')==sha(base/'weights.csv')
