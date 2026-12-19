from base import *
import base,time
from dataclasses import fields
start=time.monotonic()
arm=sys.argv[2];sd=int(sys.argv[3])
base.arm=arm
m=model(arm,sd)
pins={(r['arm'],int(r['seed'])):r['sha'] for r in read(old/'run01/identity.csv')}
assert len(pins)==35 and tables['weights'][0]['sha']==pins[arm,sd]
dump(out/'weight.csv',tables['weights'])
def emit(*x):print(int(time.monotonic()-start),*x,flush=True)
def solve(examples,T):
    x=collate(examples).inputs
    l=m._layout(x);s=m.initial_state(x);h=[None]
    for t in range(T):
        z=m._step(x,s,l);s=z.state
        p=decision(z).numpy()
        for i,e in enumerate(examples):p[i,e.source]=e.base
        h.append((p,s))
    return x,h
def run(x,h,requests):
    # t, recipient state, donor state, donor node, replaced node, graph index, target
    for j in range(0,len(requests),32):
        req=requests[j:j+32]
        tt,ii,bb,dd,uu,gg,vv=map(list,zip(*req))
        xx=replace(x,**{k.name:getattr(x,k.name)[gg] for k in fields(x)})
        ss=tuple(torch.stack([h[t][1][k][i] for t,i,*_ in req]) for k in range(3))
        a=np.arange(len(req))
        hard0=np.stack([h[t][0][i] for t,i,*_ in req])
        for i,(t,_,b,d,u,_,_) in enumerate(req):
            for k in range(3):ss[k][i,u]=h[t][1][k][b,d]
            hard0[i,u]=h[t][0][b,d]
        lay=m._layout(xx)
        z=m._step(xx,ss,lay);p=decision(z).numpy()
        q=decision(m._step(xx,z.state,lay)).numpy()
        def relax(ys):
            inc=ys[a[:,None,None],xx.neighbors.numpy()]
            val=np.where((inc>=0)&xx.edge_mask.numpy(),inc+xx.weights.numpy(),9999).min(-1)
            return np.where(xx.source.numpy(),xx.base.numpy()[:,None],np.where(val==9999,-1,val)).astype(int)
        one=relax(hard0);two=relax(one)
        for i,v in enumerate(vv):
            if i==0 or len(sys.argv)>4:
                src=int(torch.where(xx.source[i])[0].item())
                n=int(xx.valid[i].sum().item())
                g=Graph(n,src,int(xx.base[i]),tuple((int(p0),j,int(w)) for j in range(n) for p0,w in zip(xx.neighbors[i,j].tolist(),xx.weights[i,j].tolist()) if w))
                b,c=calc(g,hard(g,hard0[i]))
                assert (enc(b[v]),enc(c[v]))==(one[i,v],two[i,v])
            yield tuple(map(int,(p[i,v],q[i,v],one[i,v],two[i,v])))
def batch(k,items,exs):
    es=[];req=[];info=[]
    for r,e in items:
        es.extend([exs[r['i']],e])
    x,h=solve(es,max(r['t'] for r,e in items)+1)
    gs=list(map(graph,es))
    for pos,(r,e) in enumerate(items):
        v,u,t=r['v'],r['u'],r['t']
        sel=[pos*2,pos*2+1]
        near=local(gs[sel[0]],v)|local(gs[sel[1]],v)
        # Same local check as 088, plus unchanged direct predecessors in rewire
        need={v}|{a for i in sel for b in (u,v) for a,w in gs[i].incoming[b]}
        truth=[es[sel[0]].distance[-1],dijkstra(gs[sel[1]])]
        ok=all(h[t][0][i,j]==truth[b][j] for b,i in enumerate(sel) for j in need)
        ok=ok and all(h[t+1][0][i,v]==truth[b][v] for b,i in enumerate(sel))
        full=ok and all(h[t][0][i,j]==truth[b][j] for b,i in enumerate(sel) for j in near)
        for left in (0,1):
            a,b=sel[left],sel[1-left]
            oldv,newv=int(truth[left][v]),int(truth[1-left][v])
            for g in (a,b):req.append((t,a,b,u,u,g,v))
            info.append(dict(r,sign=newv-oldv,left=left,ok=int(ok),full=int(full),orig=oldv,change=newv))
    stream=run(x,h,req)
    for r in info:
        a,a2,l1,l2=next(stream);b,b2,r1,r2=next(stream)
        if r['ok']:assert (l1,r1)==(r['change'],r['change'])
        yield dict(r,a=a,b=b,a2=a2,b2=b2,l1=l1,l2=l2,r1=r1,r2=r2)
def live(k,idx,by,exs):
    es=[exs[i] for i in idx]
    x,h=solve(es,max(r['t'] for i in idx for r in by[i])+2)
    req=[];info=[]
    for ix,i in enumerate(idx):
        e=exs[i];g=graph(e)
        for r in by[i]:
            t,u,v,d=r['t'],r['u'],r['v'],r['j']
            ok=all(h[t][0][ix,j]==e.distance[t,j] for j in local(g,v)|{d}) and h[t+1][0][ix,v]==r['goal']
            req.append((t,ix,ix,d,u,ix,v))
            info.append(dict(r,ok=int(ok),ctrl=int(h[t+1][0][ix,v])))
    for r,(a,a2,o,z) in zip(info,run(x,h,req),strict=True):
        if r['ok']:assert o==r['one'],(r,o,z)
        yield dict(r,a=a,a2=a2,o=o,z=z)
for k in SPLITS:
    with (here/'sites2'/(k+'.pkl')).open('rb') as stream:exs,selected=pickle.load(stream)
    items=[(r,e) for r,e in selected if e is not None]
    by=defaultdict(list)
    for r,e in selected:
        if e is None:by[r['i']].append(r)
    if len(sys.argv)>4:items=items[:4]+items[-1:];by=dict(list(by.items())[:3])
    rows=[]
    for j in range(0,len(items),16):rows.extend(batch(k,items[j:j+16],exs))
    dump(out/(k+'pair.csv'),rows)
    emit(k,'pair',len(rows),sum(r['ok'] for r in rows))
    rr=[]
    for j in range(0,len(by),16):rr.extend(live(k,list(by)[j:j+16],by,exs))
    dump(out/(k+'active.csv'),rr)
    emit(k,'active',len(rr),sum(r['ok'] for r in rr))
(out/'done').write_text('ok')
