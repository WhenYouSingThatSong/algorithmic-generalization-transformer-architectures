"""PLAN-015 | site census + frozen replay. Run in the server repository root."""
from pathlib import Path
import hashlib, sys
here=Path(__file__).parent
old=here.parent/'plan015-review088-v1'
def pinned(n,h):
    b=(old/n).read_bytes()
    assert hashlib.sha256(b).hexdigest()==h
    return b.decode()
prev=pinned('replay.py','1ed330c760f3c70155dcb667325da53196de1f808bff44e269d2006fcf146b99')
exact=pinned('exact.py','a060f9eab77cca503bbe88ab0711afc142811e8d43e9a461eeeef45d4c9edd00')
exec(prev[:prev.index('def choices(')])
from simulator import step
exec(exact[exact.index('def graph('):exact.index('def trace(')])
exec(prev[prev.index('def decision('):prev.index('def paired(')])
# As in 088 except enumerate one qualifying edge change for EVERY possible v.
sitecode=prev[prev.index('def choices('):prev.index('def decision(')]
assert sitecode.count('return dict(gid=')==1
exec(sitecode.replace('return dict(gid=','yield dict(gid=').rstrip()+'\n            break\n')

def around(g,v):
    one={j for j,w in g.incoming[v]}
    return {v}|one|{k for j in one for k,w in g.incoming[j]}
def same_local(g,s,ref,v):
    return int(all(s[j]==ref[j] for j in around(g,v)))
def storage(name,rows):
    if not rows:return
    f=out/(name+'.csv')
    with f.open('x',newline='') as st:
        w=csv.DictWriter(st,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(name,len(rows),sha(f),flush=True)
def fmt(x):return tuple(enc(v) for v in x)
def active(ex):
    g=graph(ex)
    for t in range(1,ex.depth-1):
        a=hard(g,ex.distance[t])
        b,c=calc(g,a)
        assert fmt(b)==tuple(ex.distance[t+1]) and fmt(c)==tuple(ex.distance[t+2])
        for v in range(g.n):
            if v==g.source or a[v] is None or not a[v]>=b[v]>c[v]:continue
            parents=[i for i,w in g.incoming[v] if a[i]!=None and a[i]+w==b[v]]
            assert parents
            u=min(parents)
            if u==g.source:continue
            others=[j for j in range(g.n) if j not in (u,v,g.source) and a[j]!=None]
            for d in [-1,1]:
                valid=[i for i in others if a[i]==a[u]]
                wrong=[i for i in others if a[i]==a[u]+d]
                m=list(a);m[u]+=d
                r,s=calc(g,tuple(m))
                if not (valid and wrong):continue
                # Prioritize similar indegree and the same number of currently reachable in-neighbors.
                def cost(i,j):
                    deg=lambda k: len(g.incoming[k])
                    reach=lambda k: sum(a[p]!=None for p,w in g.incoming[k])
                    return abs(deg(i)-deg(j))+abs(reach(i)-reach(j))
                i,j=min(((i,j) for i in valid for j in wrong),key=lambda ij:(cost(*ij)+sum(cost(u,k) for k in ij),*ij))
                yield dict(gid=ex.seed,t=t,H=ex.depth,v=v,u=u,sign=d,same=i,wrong=j,
                    O=a[v],truth=b[v],two=c[v],bad1=enc(r[v]),bad2=enc(s[v]),
                    down=int(a[v]>b[v]),unique=int(len(parents)==1),
                    moves=int(r[v]!=b[v]),logical=int(s[v]==c[v] and r[v]==b[v]+d and a[v]>b[v] and len({a[v],r[v],s[v]})==3))
def timing(ex):
    for ix,e in enumerate(choices(ex,2)):
        gs=[graph(z) for z in e['ex']]
        tr=[clean_trace(g) for g in gs]
        # Select earliest t where both 2-hop neighborhoods are final in reference.
        ns=around(gs[0],e['v'])
        assert ns==around(gs[1],e['v'])
        t=max(next(k for k,y in enumerate(q.distances) if all(y[j]==q.distances[-1][j] for j in ns)) for q in tr)
        h=min(q.H for q in tr)
        if t>h-2:continue
        assert t>=1 and all(q.distances[t+1]!=q.distances[t] for q in tr)
        yield dict(gid=ex.seed,v=e['v'],u=e['u'],p=e['fr'],early=t,late=e['T'],H=tr[0].H,Halt=tr[1].H,
                   first=int(ix==0),shift=e['delta'],site=e)
pools={k:graphs(args,k)[96:128] for k in ('test_id','sparse')}
A={k:[r for x in pool for r in active(x)] for k,pool in pools.items()}
B={k:[r for x in pool for r in timing(x)] for k,pool in pools.items()}
for k in pools:
    def count(rs):return len(rs),len({r['gid'] for r in rs})
    print(k,'stimuli',count(A[k]),'down',count([r for r in A[k] if r['down']]),'distinct',count([r for r in A[k] if r['logical']]),'timing',count(B[k]),'first',count([r for r in B[k] if r['first']]),flush=True)
storage('active_sites',[dict(task=k,**r) for k in pools for r in A[k]])
storage('timing_sites',[dict(task=k,**{a:b for a,b in r.items() if a!='site'}) for k in pools for r in B[k]])
