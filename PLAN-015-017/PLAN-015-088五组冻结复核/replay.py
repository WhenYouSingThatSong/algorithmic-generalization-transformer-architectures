"""PLAN 015 / 088. Frozen models only. Run from server repository root.
Site selection, historical events & normal tests from bf2.py SHA256
25692276fade75249090731b680f0f849b80ca042f0f6602e6b583acccbd55e5.
Output directory must not exist. Example: python -B replay.py tmp/my-new-run
"""
from pathlib import Path
from collections import Counter,defaultdict
import csv,hashlib,json,sys,numpy as np,torch
torch.set_num_threads(1)
torch.set_grad_enabled(False)
torch.set_float32_matmul_precision('highest')
out=Path(sys.argv[1])
out.mkdir()
tables=defaultdict(list)

def put(name, **kw):
    tables[name].append(dict(arm=arm,**kw))

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

from types import SimpleNamespace
from dataclasses import replace
torch.set_num_interop_threads(1)
sys.path.insert(0,'PLAN-014')
from frozen_long import get_model,graphs,sources
from stage1_data import collate
from simulator import Graph,clean_trace,dijkstra
from stage1_model import ModelConfig,LoopModel
args=SimpleNamespace(data=Path('tmp'), d_root=Path('tmp/plan014-s2-d01'))
pins=dict(line.split() for line in """D2-42 1823af4258efa7cfe274102023909865643b4b30bc96eea6a43e4a215ffc81b3
D3-42 34ab17a5693ffbc4b030192934d2844608479c042dfba29feb4b4599562e3dae
D2-1234 01f834390bb3b85e9e0454bd770a6c77f6eb4a3f5f23c439d11da55ed6569e5a
D3-1234 6e6be5bfff28099c47b6f51ff1f61609361bc30f4360d17752165d0860ea0a74
D2-7 df61dadddf9a1ab6f51ee1406d4250806222bf1b35c809349da16990ca71edda
D3-7 fb8833eeba9cbcea3512c3ac13ecf39aa17cee928b56a87bc06f91ed614b334b
D2-2024 a6e643f9b4c4873a4a1879a8929c6fc2009ab1804736b3392a47985f10834b1a
D3-2024 db921ecbb082d66c5b166b0cb28c2b583fcbc7331dca077059dcd56e26991b68
D2-2025 45fad2d5fad5aec60cb722722d3b294ae793e3ab049789d11c317171a6264c83
D3-2025 cccf03b1ce7ffed6f21fceeedfb244061ac70ae4c3f306f7fd190fff9ce6769d
D2-2026 8bc3b05c62fc2175a00dbf4f6a1e0c4e2d4144b25767b254565223291f426801
D3-2026 431b5ff235890894a9f8c020cb25bf32189fa04257b9c8cce43ee52f688ae922
D2-7777 a0d2bc2ddef68380f07d8e65cd84a9cf04c4ca4ac85a3d64337f8bde81ec9b06
D3-7777 24937bbfccc9ee360ef64633aa48902662c3d1aeb91a3ff8b42b6c67113f63b8""".splitlines())
assert len(pins)==14

def model(arm,seed):
    if arm not in ('D2','D3'):
        tag='D' if arm=='D1' else arm
        m=get_model(args,tag,seed,'cpu')
        digest=sources(tag,seed)[1]
    else:
        folder=args.data/'plan016-supervision113-v2/runs'/f'{arm}-short-{seed}'
        path=folder/'last.pt'
        meta=json.loads((folder/'trained.json').read_text())
        digest=sha(path)
        assert digest==pins[f'{arm}-{seed}']==meta['hashes']['last.pt']
        assert (meta['arm'],meta['seed'],meta['hold'])==(arm,seed,'short')
        c=torch.load(path,map_location='cpu',weights_only=True)
        assert (c['seed'],c['epoch'],c['scheduler']['last_epoch'])==(seed,10,6250)
        m=LoopModel(ModelConfig(**c['config']))
        m.load_state_dict(c['model'],strict=True)
    put('weights',seed=seed,sha=digest,config=str(m.config))
    assert m.config.arm=='C' and len(m.layers)==2 and m.uses_codebook
    return m.eval()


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
        layers=[]
        hooks=[layer.register_forward_hook(lambda layer,args,z: layers.append(z[0])) for layer in M.layers]
        y=apply(mixed)
        for handle in hooks:handle.remove()
        assert len(layers)==2
        following=decision(M._step(x,y.state,layout))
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
            def gap(a):
                return float(torch.linalg.vector_norm((a[l,v]-a[r,v]).flatten()))
            h1,h2,code,reach,hidden=map(gap,(*layers,*y.state))
            assert h1<1e-4
            if hop==3:assert max(h2,hidden,code,reach)<1e-4
            margin=y.distance_logits[:,v,Z[v]]-y.distance_logits[:,v,Y[v]]
            put('events',task=tag,seed=seed,gid=e['gid'],u=u,v=v,src=e['fr'],dst=e['to'],start=e['orig'],
                left=left,t=t,old=Y[v],new=Z[v],uold=Y[u],unew=Z[u],eligible=int(clear),
                hold=int(post[l,v]),fix=int(post[r,v]),normal=int(n0[l,v]),normal2=int(n1[r,v]),
                both=int(post2[l,v]),uhold=int(post[l,u]),ufix=int(post[r,u]),phold=float(p[l]),pfix=float(p[r]),diff=diff,reach_diff=dr,
                hold2=int(following[l,v]),fix2=int(following[r,v]),uhold2=int(following[l,u]),ufix2=int(following[r,u]),
                gap1=h1,gap2=h2,code=code,reach=reach,hidden=hidden,marginL=float(margin[l]),marginR=float(margin[r]))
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
                    put('updates',task=split,seed=seed,gid=e.seed,v=v,t=t,old=a,new=b,pred=post[i,v])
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
hist=Path("tmp/plan015-c-088/bf2/events.csv")
assert sha(hist)=="91d2661d871d4a74696e1d2d2fdd7a2ed80613300b3f852d3ab4580c88b75235"
for arm in ['C','TF-C','D1','D2','D3']:
    for seed in [7,42,1234,2024,2025,2026,7777]:
        M=model(arm,seed)
        for split,pool in pools.items():
            normal(M,seed,split,pool)
            for hop in (2,3):
                paired(M,seed,split+str(hop),cases[split,hop],hop)
        print(arm,seed,flush=True)
    if arm=='C':
        with hist.open() as fp:
            a=list(csv.DictReader(fp))
        assert len(a)==len(tables['events'])==1484
        for h,row in zip(a,tables['events'],strict=True):
            for k,val in h.items():
                if k in ('phold','pfix','diff','reach_diff'):
                    assert abs(row[k]-float(val))<1e-5,(k,val,row[k])
                else:
                    assert str(row[k])==val,(k,val,row[k])
        print('C historical replay verified',flush=True)
assert len(tables['events'])==7420
for name,rows in tables.items():
    f=out/(name+'.csv')
    with f.open('x',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(name,len(rows),sha(f),flush=True)
