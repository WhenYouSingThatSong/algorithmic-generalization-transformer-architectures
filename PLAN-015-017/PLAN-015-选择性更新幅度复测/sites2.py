from base import *
# Exact graph only, original graph + one edge weight (or separately rewired predecessor).
def stable(ex,rewire):
    g=graph(ex)
    y=list(map(int,ex.distance[-1]))
    assert tuple(y)==dijkstra(g)
    def par(i):
        h=[j for j,w in g.incoming[i] if y[j]+w==y[i]]
        return h[0] if len(h)==1 and i!=g.source else None
    options=[]
    for v in range(g.n):
        u=par(v)
        if u is None:continue
        p=par(u)
        nb={j for j,w in g.incoming[v]}
        if p is None or p in nb:continue
        inc=dict(g.incoming[u])
        w=inc[p]
        for sign in ([1,-1] if ex.seed%2==0 else [-1,1]):
            bound=min([99]+[y[k]+ww-y[i]-1 for i,z in [(v,u),(u,p)] for k,ww in g.incoming[i] if k!=z]) if sign>0 else 999
            if not rewire:
                d=min(bound,5-w if sign>0 else w-1)
                if d>0:options.append((-d,v,u,p,p,sign,w))
            elif bound>=5:
                for q in range(g.n):
                    if q in inc or q in nb or q in (v,u):continue
                    ww=y[u]+sign*5-y[q]
                    if 1<=ww<=5:
                        options.append((abs(ww-w),v,u,p,q,sign,w))
    for rank,v,u,p,q,sign,w in sorted(options,key=lambda x:x[0]):
        nb={k for k,_ in g.incoming[v]}-{u}
        check=nb|{k for k,_ in g.incoming[u]}|{q}
        pool=[]
        for d in ([5] if rewire else range(1,1-rank)):
            ww=y[u]+sign*d-y[q]
            assert 1<=ww<=5
            G=Graph(g.n,g.source,g.base,tuple((q,u,ww) if (i,j)==(p,u) else (i,j,a) for i,j,a in g.edges))
            z=dijkstra(G)
            if None in z or max(z)>=144 or any(z[k]!=y[k] for k in check) or any(z[k]-y[k]!=sign*d for k in (v,u)):break
            tr=clean_trace(G)
            assert tr.distances[-1]==z
            if tr.parents[-1][v]!=(u,) or tr.parents[-1][u]!=(q,):break
            ns=ex.neighbors.copy();ws=ex.weights.copy()
            idx=np.flatnonzero((ns[u]==p)&(ws[u]>0)).item()
            ns[u,idx]=q;ws[u,idx]=ww
            copy=replace(ex,neighbors=ns,weights=ws)
            assert graph(copy).edges==G.edges
            pool.append((dict(v=v,u=u,p=p,q=q,w=w,ww=ww,delta=sign*d,H=tr.H,old=y[v],new=z[v]),copy))
        if pool and (rewire or len(pool)==-rank):
            t=max([ex.depth]+[r['H'] for r,_ in pool])+2
            return [(dict(r,t=t),e) for r,e in pool]
    return []
# Active test: choose 1 site per graph and direction for each condition, as many matched amplitudes as possible.
def active(ex):
    g=graph(ex)
    best={}
    for t in range(1,ex.depth-1):
        A,B,C=[list(map(int,row)) for row in ex.distance[t:t+3]]
        donors=defaultdict(list)
        for j,x in enumerate(A):
            if x>=0 and j!=g.source:donors[x].append(j)
        for v in range(g.n):
            if v==g.source or A[v]<0 or A[v]<B[v] or (A[v]==B[v]==C[v]):continue
            kind='hold' if A[v]==B[v] else 'update'
            items=sorted((A[i]+w,i) for i,w in g.incoming[v] if A[i]>=0)
            if not items:continue
            assert items[0][0]==B[v]
            u=items[0][1]
            if u==g.source:continue
            alt=items[1][0] if len(items)>1 else 999
            for s in (-1,1):
                key=(kind,s)
                rows=[]
                for d in range(1,6):
                    if alt<=B[v]+s*d:continue
                    candidates=[j for j in donors[A[u]+s*d] if j not in (v,u)]
                    if not candidates:continue
                    j=min(candidates,key=lambda x:(abs(len(g.incoming[x])-len(g.incoming[u])),x))
                    rows.append(dict(t=t,u=u,v=v,j=j,delta=s*d,old=A[v],goal=B[v],later=C[v],one=B[v]+s*d,kind=kind))
                if rows and len(rows)>len(best.get(key,[])):best[key]=rows
    return sum(best.values(),[])
for k in SPLITS:
    examples=list(graphs(args,k))
    assert len(examples)==500
    selected=[]
    for family in ('edge','rewire','active'):
        groups=[]
        for i,e in enumerate(examples):
            if family=='active':site=[(r,None) for r in active(e)]
            else:site=stable(e,family=='rewire')
            if site:groups.append((i,site))
            if family=='active' and len(groups)>=128:break
            if family=='rewire' and len(groups)>=48:break
            if family=='edge' and sum(len(x)==4 for _,x in groups)>=48:break
        if family=='edge':groups.sort(key=lambda x:-len(x[1]))
        chosen=groups[:128 if family=='active' else 48]
        print(k,family,'scanned',i+1,'candidates',len(groups),'selected',len(chosen),'lengths',Counter(len(x) for _,x in chosen),flush=True)
        for i,site in chosen:
            for r,e in site:
                selected.append((dict(r,k=k,f=family,i=i,gid=int(examples[i].seed)),e))
    with (out/(k+'.pkl')).open('xb') as stream:pickle.dump((examples,selected),stream)
    for f in ('edge','rewire','active'):
        rows=[r for r,e in selected if r['f']==f]
        if rows:dump(out/(k+f+'.csv'),rows)
