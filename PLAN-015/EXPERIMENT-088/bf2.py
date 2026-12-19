from score2 import *
from types import SimpleNamespace
from dataclasses import replace
torch.set_num_interop_threads(1)
sys.path.insert(0,'PLAN-014')
from frozen_long import get_model,graphs,sources
from stage1_data import collate
from simulator import Graph,clean_trace,dijkstra
args=SimpleNamespace(data=Path('tmp'))

def choices(ex,hop):
    # pick one site per graph and condition using only exact transitions; counterbalance weight signs via graph id
    n=len(ex.neighbors);src=ex.source
    g=Graph(n,int(src),int(ex.base),tuple((int(u),v,int(w)) for v in range(n) for u,w in zip(ex.neighbors[v],ex.weights[v]) if w))
    Y=np.array(dijkstra(g))
    assert np.array_equal(Y,ex.distance[-1])
    def pred(v):
        a=[u for u,w in g.incoming[v] if Y[u]+w==Y[v]]
        if len(a)==1:return a[0]
    for v in range(n):
        if v==src:continue
        u=pred(v)
        if u is None or u==src:continue
        p=pred(u)
        if p is None:continue
        nbs=[k for k,w in g.incoming[v]]
        if p in nbs:continue
        to=u if hop==2 else p
        fr=p if hop==2 else pred(p)
        if fr is None or to==src:continue
        idx=np.flatnonzero((ex.neighbors[to]==fr)&(ex.weights[to]>0)).item()
        old=int(ex.weights[to,idx])
        for shift in ([1,-1] if ex.seed%2==0 else [-1,1]):
            if not 1<=old+shift<=5:continue
            G=Graph(n,g.source,g.base,tuple((a,b,w+shift if (a,b)==(fr,to) else w) for a,b,w in g.edges))
            tr=clean_trace(G)
            Z=np.array(dijkstra(G))
            if not np.array_equal(Z,tr.distances[-1]) or max(Z)>=144:continue
            if Z[v]!=Y[v]+shift or Z[u]!=Y[u]+shift:continue
            if len(tr.parents[-1][v])!=1 or len(tr.parents[-1][u])!=1:continue
            if any(Y[k]!=Z[k] for k in nbs if k!=u):continue
            if hop==2 and any(Y[k]!=Z[k] for k,w in g.incoming[u]):continue
            weights=ex.weights.copy();weights[to,idx]=old+shift
            # Only inputs are taken from this copy. All paired truths come from the two exact simulators.
            return dict(gid=int(ex.seed),v=v,u=u,to=to,fr=fr,orig=old,delta=shift,T=max(ex.depth,tr.H)+2,
                        need=sorted(set([v]+nbs+[k for k,w in g.incoming[u]])),ex=[ex,replace(ex,weights=weights)],Y=[Y,Z])
def decision(o):
    return torch.where(o.reach_logit>=0,o.distance_logits.argmax(-1),-1)
def paired(M,seed,tag,items,hop):
    if not items:return
    batch=collate([x for e in items for x in e['ex']])
    x=batch.inputs;layout=M._layout(x);state=M.initial_state(x)
    bank=[];pred=[]
    for _ in range(max(e['T'] for e in items)+1):
        z=M._step(x,state,layout);state=z.state
        bank.append(state);pred.append(decision(z))
    def stack(s):return tuple(torch.stack([bank[e['T']-1][j][2*i+s] for i,e in enumerate(items)]) for j in range(3))
    def apply(s):
        state=tuple(v.repeat_interleave(2,0) for v in s)
        return M._step(x,state,layout)
    a,b=stack(0),stack(1)
    for left in (0,1):
        A,B=(a,b) if left==0 else (b,a)
        mixed=[v.clone() for v in A]
        both=[v.clone() for v in A]
        for i,e in enumerate(items):
            for j in range(3):
                u,v=e['u'],e['v']
                mixed[j][i,u]=B[j][i,u]
                both[j][i,[u,v]]=B[j][i,[u,v]]
        y=apply(mixed)
        # Evaluate the opposite edge in the very same batch slot to avoid shape/alignment drift.
        perm=torch.arange(len(items)*2)^1
        swap_x=replace(x,weights=x.weights[perm])
        check=M.step(swap_x,tuple(q.repeat_interleave(2,0) for q in mixed))
        assert torch.equal(decision(check),decision(y)[perm])
        old=apply(A);other=apply(B);doub=apply(both)
        post,n0,n1,post2=map(decision,(y,old,other,doub))
        for i,e in enumerate(items):
            l=2*i+left;r=2*i+1-left
            u,v,t=e['u'],e['v'],e['T']
            Y=e['Y'][left];Z=e['Y'][1-left]
            clear=True
            for m,truth in [(l,Y),(r,Z)]:
                assert (n0 if m==l else n1)[m,v]==pred[t][m,v]
                for j in e['need']:
                    if j!=e['ex'][0].source and pred[t-1][m,j]!=truth[j]:clear=False
            diff=(y.distance_logits[l,v]-y.distance_logits[r,v]).abs().max().item()
            dr=float((y.reach_logit[l,v]-y.reach_logit[r,v]).abs())
            if hop==3:
                assert e['to']!=v and not ((x.neighbors[l,v]==e['to'])&x.edge_mask[l,v]).any()
                assert torch.equal(y.distance_logits[l,v],check.distance_logits[l,v])
                assert torch.equal(y.reach_logit[l,v],check.reach_logit[l,v])
                assert max(diff,dr)<1e-4 and post[l,v]==post[r,v]
            # weight changed only at the endpoint 'to', including identical masks
            assert (x.weights[l]!=x.weights[r]).sum()==1
            p=y.distance_logits[:,v].softmax(-1)[:,Z[v]]
            put('events',task=tag,seed=seed,gid=e['gid'],u=u,v=v,src=e['fr'],dst=e['to'],start=e['orig'],
                left=left,t=t,old=Y[v],new=Z[v],uold=Y[u],unew=Z[u],eligible=int(clear),
                hold=int(post[l,v]),fix=int(post[r,v]),normal=int(n0[l,v]),normal2=int(n1[r,v]),
                both=int(post2[l,v]),uhold=int(post[l,u]),ufix=int(post[r,u]),phold=float(p[l]),pfix=float(p[r]),diff=diff,reach_diff=dr)
def normal(M,seed,split,pool):
    batch=collate(pool);x=batch.inputs
    state=M.initial_state(x);layout=M._layout(x)
    c=Counter()
    for t in range(1,max(e.depth for e in pool)+1):
        z=M._step(x,state,layout);state=z.state;post=decision(z).numpy()
        if t>1:
            for i,e in enumerate(pool):
                if t>e.depth:continue
                for v in range(len(e.neighbors)):
                    if v==e.source:continue
                    a,b=e.distance[t-1:t+1,v]
                    if a<0 or b>=a or prev[i,v]!=a:continue
                    j=e.neighbors[v][e.weights[v]>0]
                    if not np.array_equal(prev[i,j],e.distance[t-1,j]):continue
                    c['n']+=1;c['new']+=int(post[i,v]==b);c['old']+=int(post[i,v]==a)
        prev=post.copy()
        for i,e in enumerate(pool):prev[i,e.source]=e.base
    put('normal',task=split,seed=seed,N=c['n'],new=c['new'],old=c['old'])
pools={k:graphs(args,k)[96:128] for k in ('test_id','sparse')}
cases={}
for split,pool in pools.items():
    for hop in [2,3]:
        cases[split,hop]=[a for e in pool if (a:=choices(e,hop))]
        print(split,hop,len(cases[split,hop]),flush=True)
for seed in [7,42,1234,2024,2025,2026,7777]:
    M=get_model(args,'C',seed,'cpu').eval()
    assert M.config.arm=='C' and len(M.layers)==2 and M.uses_codebook
    put('weights',seed=seed,sha=sources('C',seed)[1],config=str(M.config))
    for split,pool in pools.items():
        normal(M,seed,split,pool)
        for hop in (2,3):
            paired(M,seed,split+str(hop),cases[split,hop],hop)
    print('BF',seed,flush=True)
report()
