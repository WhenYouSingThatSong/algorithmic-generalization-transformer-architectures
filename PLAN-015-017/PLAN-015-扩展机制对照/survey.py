"""Reference-only site census. Run at server repository root, argv[1] a new directory."""
from common import *
import gzip,zlib
from functools import lru_cache
from collections import Counter,defaultdict
def key(*x):return zlib.crc32(str(x).encode())
def choose(rows,parts):
    return min(rows,key=lambda a:(-a['distinct'],key(*(a[p] for p in parts))))
def survey(e):
    N=len(e.neighbors); s=e.source; h=e.depth
    a=np.asarray(e.distance,dtype=int)
    a=np.where(a<0,9999,a)
    a=np.concatenate((a,np.repeat(a[-1:],4,axis=0))).tolist()
    final=[next(t for t in range(h) if a[t][j]==a[h][j]) for j in range(N)]
    inc=[[(int(i),int(w),k) for k,(i,w) in enumerate(zip(nbs,ws)) if w] for nbs,ws in zip(e.neighbors,e.weights)]
    loc=[{v}|{i for i,w,k in inc[v]}|{p for i,w,k in inc[v] for p,z,b in inc[i]} for v in range(N)]
    done=[max(final[i] for i in j) for j in loc]
    for t in range(1,h+3):
        d,plus,two=a[t:t+3]
        deg=[(len(J),sum(d[i]<9999 for i,w,k in J)) for J in inc]
        vals=defaultdict(list)
        for j,m in enumerate(d):
            if j!=s and m<9999:vals[m].append(j)
        @lru_cache(None)
        def edge(u,sign):
            # A shortest walk with positive costs enters u exactly once. Change an incoming edge.
            W=[(a[t-1][i]+w,w,k) for i,w,k in inc[u]]
            assert min(r[0] for r in W)==d[u]
            opts={}
            for q,w,k in W:
                for shift in (sign,-sign):
                    if not 1<=w+shift<=5:continue
                    diff=min(v+shift*(j==k) for v,_,j in W)-d[u]
                    if diff in (sign,0) and diff not in opts:opts[diff]=(k,shift)
            return opts.get(sign,(-1,0))+opts.get(0,(-1,0))
        @lru_cache(None)
        def similar(u,m):
            return sorted(vals[m],key=lambda i:(abs(deg[u][0]-deg[i][0])+abs(deg[u][1]-deg[i][1]),i))
        for v in range(N):
            if v==s or d[v]>=9999:continue
            O,Y,Z=d[v],plus[v],two[v]
            phase=('advance' if Y>Z else 'lastdown') if O>Y else ('hold' if Y>Z else ('plateau' if t<final[v] else 'just' if t==final[v] else 'late'))
            best=[u for u,w,k in inc[v] if d[u]+w==Y]
            for u in best:
                if u==s:continue
                same=next((i for i in similar(u,d[u]) if i not in (u,v)),-1)
                for sign in (-1,1):
                    wrong=next((i for i in similar(u,d[u]+sign) if i!=v),-1)
                    ia,da,ib,db=edge(u,sign)
                    one=Y+sign if sign<0 or len(best)==1 else Y
                    second=min((e.base if j==s else min(d[i]+w+(i==u)*sign for i,w,k in inc[j]))+c for j,c,l in inc[v])
                    yield dict(gid=int(e.seed),t=t,H=h,u=u,v=v,sign=sign,phase=phase,O=O,Y=Y,Z=Z,
                        U=d[u],one=one,two=second,nopt=len(best),same=same,wrong=wrong,ia=ia,da=da,ib=ib,db=db,
                        has_node=int(min(same,wrong)>=0),has_edge=int(min(ia,ib)>=0),moves=int(one!=Y),
                        distinct=int(len({O,Y,one,second})==4),legacy=int(O>Y>Z and second==Z and len({O,Y,one,second})==4),
                        vt=final[v],ut=final[u],local=done[v],recent_u=int(d[u]!=a[t-1][u]),recent_v=int(O!=a[t-1][v]))
def select(R):
    by=defaultdict(list);pairs=defaultdict(list)
    for r in R:
        if r['has_node'] and r['has_edge'] and r['moves']:
            by[r['phase']].append(r)
            pairs[r['t'],r['u'],r['sign']].append(r)
    cols='gid t u v sign'.split()
    for ph,L in by.items():
        yield dict(choose(L,cols),role='main')
    duo=[]
    for (t,u,sg),L in pairs.items():
        # The exact same donor must serve both children.
        for a in L:
            if a['O']!=a['Y']:continue
            for b in L:
                if b['O']==b['Y']:continue
                if a['same']==b['same'] and a['wrong']==b['wrong']:duo.append((a,b))
    if duo:
        a,b=min(duo,key=lambda z:key(*(z[0][p] for p in cols),z[1]['v']))
        yield dict(a,role='sibhold')
        yield dict(b,role='sibdown')
if __name__=='__main__':
    counts=Counter();selected=[];info=[];sid=0
    with gzip.open(out/'pool.csv.gz','xt',newline='',compresslevel=2) as f:
        w=None
        for task in tasks:
            for e in pool(task):
                R=list(survey(e));S=list(select(R))
                info.append(dict(task=task,gid=e.seed,n=len(e.neighbors),H=e.depth,base=e.base,candidates=len(R),selected=len(S)))
                flags=set()
                for r in R:
                    z=dict(task=task,**r)
                    if w is None:
                        w=csv.DictWriter(f,fieldnames=list(z));w.writeheader()
                    w.writerow(z)
                    for kind,test in [('enumerated',1),('moved',r['moves']),('node',r['has_node']),('edge',r['has_edge']),('sourced',r['has_edge'] and r['has_node'] and r['moves']),('strict',r['legacy'] and r['has_edge'] and r['has_node'])]:
                        if test:
                            tag=(task,r['phase'],r['sign'],kind)
                            counts[tag,'n']+=1;flags.add(tag)
                for r in S:
                    sid+=1;selected.append(dict(sid=sid,task=task,**r))
                    for kind in [r['role']]+(['selected_strict'] if r['legacy'] and r['role']=='main' else []):
                        tag=(task,r['phase'],r['sign'],kind)
                        counts[tag,'n']+=1;flags.add(tag)
                for tag in flags:counts[tag,'graphs']+=1
            print(task,len(info),len(selected),Counter(r['phase'] for r in selected if r['task']==task),flush=True)
    save('sites.csv',selected);save('graphs.csv',info)
    save('census.csv',[dict(task=k[0],phase=k[1],sign=k[2],kind=k[3],n=v,graphs=counts[k,'graphs']) for (k,b),v in sorted(counts.items()) if b=='n'])
    for p in out.iterdir():print(p.name,sha(p))
