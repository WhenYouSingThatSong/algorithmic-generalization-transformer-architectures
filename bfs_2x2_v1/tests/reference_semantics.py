"""Unmodified numpy BFS verifier extracted from the historical Phase5 evaluation."""
from collections import deque
import numpy as np

def distances(adj,s):
    # Graph convention: adj[u,v] denotes u -> v; no predicted states used.
    ans=np.full(s.shape,-1,dtype=np.int64)
    for g in range(len(s)):
        src=int(s[g].argmax());ans[g,src]=0;q=deque([src])
        while q:
            u=q.popleft()
            for v in np.flatnonzero(adj[g,u]):
                if ans[g,v]<0: ans[g,v]=ans[g,u]+1;q.append(int(v))
    return ans

def validity(p,adj,d):
    G,N=p.shape;gi=np.arange(G)[:,None];vi=np.arange(N)[None,:]
    bounds=(p>=0)&(p<N);safe=p.clip(0,N-1)
    edge=adj[gi,safe,vi];pd=d[gi,safe]
    local=bounds&edge&(pd>=0)&(pd+1==d)
    return np.where(d>0,local,bounds&(p==vi))
