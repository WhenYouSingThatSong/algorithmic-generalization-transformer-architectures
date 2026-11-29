"""Phase-1 executable specification, NOT imported by training or evaluation.

Exact canonical-parent and legal-shortest-parent metrics remain distinct.
ROOT/NONE are represented by self pointers, preserving CLRS encoding.
"""
from collections import deque
import numpy as np


def bfs(adj,s):
    adj=np.asarray(adj,dtype=bool); n=len(adj)
    d=np.full(n,-1,dtype=int);d[s]=0;q=deque([s])
    while q:
        u=q.popleft()
        for v in np.flatnonzero(adj[u]):
            if d[v]<0:d[v]=d[u]+1;q.append(v)
    p=np.arange(n)
    for v in range(n):
        if d[v]>0:
            p[v]=np.flatnonzero(adj[:,v] & (d==d[v]-1))[0]
    return d,p


def masks(d,t,s,node_mask=None):
    valid=np.ones(len(d),bool) if node_mask is None else np.asarray(node_mask,bool)
    reached=valid & (d>=0) & (d<=t)
    parent=reached & (np.arange(len(d))!=s)
    return dict(reach=reached,frontier=valid & (d==t),pointer=parent,valid=valid)


def fully_solved(adj,s,d,target_p,pred_p,pred_reach,legal=False,node_mask=None):
    valid=np.ones(len(d),bool) if node_mask is None else np.asarray(node_mask,bool)
    reach=d>=0; p=np.asarray(pred_p); n=len(d)
    if np.any((p[valid]<0)|(p[valid]>=n)):return False
    ok=p==target_p
    if legal:
        ok=np.ones(n,bool)
        for v in np.flatnonzero(valid):
            if d[v]>0:ok[v]=bool(adj[p[v],v] and d[p[v]]==d[v]-1 and d[p[v]]>=0)
            else:ok[v]=p[v]==v
    return bool(np.all((ok & (np.asarray(pred_reach)==reach))[valid]))


def masked_pointer_nll(prob,target,mask):
    # Zero eligible nodes -> exactly zero contribution, not NaN.
    ids=np.flatnonzero(mask)
    return float(-np.log(np.asarray(prob)[ids,np.asarray(target)[ids]]).mean()) if len(ids) else 0.


def test_contract():
    cases=[('single',1,[]),('chain',5,[(0,1),(1,2),(2,3),(3,4)]),
        ('star',5,[(0,i) for i in range(1,5)]),
        ('diamond',4,[(0,1),(0,2),(1,3),(2,3)]),
        ('cycle',4,[(0,1),(1,2),(2,3),(3,0)]),
        ('isolated',4,[(0,1)]),('unreachable',5,[(0,1),(2,3),(3,4)]),
        ('multilayer',7,[(0,1),(0,2),(1,3),(2,3),(3,4),(3,5),(5,6)])]
    for name,n,edges in cases:
        adj=np.zeros((n,n),bool)
        for u,v in edges:adj[u,v]=adj[v,u]=True
        d,p=bfs(adj,0)
        seen=np.arange(n)==0; state_p=np.arange(n)
        for t in range(int(d.max())+3):
            contract=masks(d,t,0)
            assert np.array_equal(seen,contract['reach'])
            expected=np.where(contract['reach'],p,np.arange(n))
            assert np.array_equal(state_p,expected)
            assert np.array_equal(contract['frontier'],d==t)
            prob=np.full((n,n),1/max(1,n))
            loss=masked_pointer_nll(prob,p,contract['pointer'])
            assert np.isfinite(loss)
            modified=p.copy();modified[~contract['pointer']]=0
            assert loss==masked_pointer_nll(prob,modified,contract['pointer'])
            old=seen.copy()
            for u in range(n):
                for v in range(n):
                    if adj[u,v] and old[u]:
                        if state_p[v]==v and v!=0:state_p[v]=u
                        seen[v]=True
        assert fully_solved(adj,0,d,p,state_p,seen)
        wrong=seen.copy();wrong[0]=False
        assert not fully_solved(adj,0,d,p,state_p,wrong)
        if name=='diamond':
            alternative=p.copy();alternative[3]=2
            assert not fully_solved(adj,0,d,p,alternative,seen)
            assert fully_solved(adj,0,d,p,alternative,seen,legal=True)
            alternative[3]=0
            assert not fully_solved(adj,0,d,p,alternative,seen,legal=True)
        # Fake padding has no influence on metrics or masked loss.
        aa=np.pad(adj,((0,1),(0,1)));dd=np.r_[d,-1];pp=np.r_[p,n]
        vm=np.r_[np.ones(n,bool),False]
        assert fully_solved(aa,0,dd,pp,np.r_[p,0],np.r_[d>=0,True],node_mask=vm)
        print(name,'PASS')
    print('REFERENCE_CONTRACT_PASS (not production model validation)')


if __name__=='__main__':test_contract()
