"""Within-graph risk sets. Compare t-1 hidden movement when own output is still right."""
from common import *
from geometry import triples
for tag in ('DAG','sparse','depth20'):
    for seed in ([42,1234] if tag=='DAG' else [42,1234,7,2024,2025,2026,7777]):
        groups=defaultdict(list)
        for gid,_,h,l,p,y,v,par,_,_,start in triples(tag,seed,new):
            ok=(p==y)
            T=len(p)
            first=np.where(ok,T,np.arange(T)[:,None]).min(0)
            step=norm(np.diff(h,axis=0))
            for t in np.unique(first[v]):
                if not 6<=t<=T-6:continue
                bad=np.array([int((~ok[t-1,ids]).sum()) if len(ids) else 0 for ids in par])
                wrong=v&(first==t)&(p[t]>=0)
                if tag=='DAG':wrong&=p[t]<23
                # Same eligibility as the first-onset table. Peers here only need be right through t.
                if not (v&(first>t+5)).any():continue
                for u in np.flatnonzero(wrong):
                    move=step[t-2]
                    for kind in ['any','equal_count']:
                        ctr=v&(first>t)
                        if kind=='equal_count':ctr&=bad==bad[u]
                        z=float(move[u]-med(move[ctr])) if ctr.any() else np.nan
                        groups[kind,int(bad[u]>0)].append((gid,z))
        for (kind,exposed),rows in sorted(groups.items()):
            delta=np.array([d for g,d in rows if np.isfinite(d)])
            gs={g for g,d in rows if np.isfinite(d)}
            gm=[med([z for g,z in rows if g==j and np.isfinite(z)]) for j in gs]
            put('matched',split=tag,seed=seed,control=kind,bad_parent=exposed,N=len(rows),paired=len(delta),
                larger=(delta>0).sum(),delta=med(delta),graphs=len(gs),graph_delta=med(gm))
flush()
