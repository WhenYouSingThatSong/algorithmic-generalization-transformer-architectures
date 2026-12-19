"""Frozen replay only. First execute sites.py to save the census."""
from pathlib import Path
import hashlib
from dataclasses import fields
site=Path(__file__).with_name('sites.py')
assert hashlib.sha256(site.read_bytes()).hexdigest()=='11bb23d7f33d2e93f11ec46c3857abc42f5652d21151be2a89f6063feb627891'
exec(site.read_bytes())
for f in ['active_sites.csv','timing_sites.csv']:
    assert sha(here/'census'/f)==sha(out/f)
def rollout(m,pool,T):
    x=collate(pool).inputs
    lay=m._layout(x)
    state=m.initial_state(x)
    bank=[None]
    for t in range(T):
        z=m._step(x,state,lay)
        state=z.state
        bank.append((state,decision(z).numpy(),z.distance_logits))
    return x,bank

def dist(a,b):
    return round(float((a-b).norm()),7)

def branch(m,x,bank,requests):
    # requests: history time, base state row, donor row, donor node, recipient, graph row
    for j in range(0,len(requests),48):
        block=requests[j:j+48]
        idx=[r[5] for r in block]
        xx=replace(x,**{k.name:getattr(x,k.name)[idx] for k in fields(x)})
        layout=m._layout(xx)
        state=tuple(torch.stack([bank[t][0][k][i] for t,i,*_ in block]) for k in range(3))
        for h,(t,i,b,d,u,g) in enumerate(block):
            for k in range(3):state[k][h,u]=bank[t][0][k][b,d]
        y=m._step(xx,state,layout)
        z=m._step(xx,y.state,layout)
        p,q=decision(y).numpy(),decision(z).numpy()
        for h in range(len(block)):yield p[h],q[h],y.distance_logits[h],y.state[2][h]

def score(x,v,c):
    return round(float(x[v,c]),6) if c is not None and 0<=c<144 else ''

def run_active(m,sd,k):
    pool=pools[k]
    idx={x.seed:i for i,x in enumerate(pool)}
    x,bank=rollout(m,pool,max(e.depth for e in pool))
    todo=[]
    for e in A[k]:
        i=idx[e['gid']]
        for a in ['u','same','wrong']:
            todo.append((e['t'],i,i,e[a],e['u'],i))
    stream=branch(m,x,bank,todo)
    for e in A[k]:
        i=idx[e['gid']]
        u,v,t=e['u'],e['v'],e['t']
        ex=pool[i]
        g=graph(ex)
        raw=hard(g,bank[t][1][i])
        ref=hard(g,ex.distance[t])
        good=same_local(g,raw,ref,v) and all(raw[j]==ref[j] for j in (e['same'],e['wrong']))
        for a in ['u','same','wrong']:
            donor=e[a]
            p,q,logits,hidden=next(stream)
            if a=='u':
                assert np.array_equal(p,bank[t+1][1][i]) and np.array_equal(q,bank[t+2][1][i])
                ctrl=p.copy()
            mixed=list(raw)
            mixed[u]=raw[donor]
            b,c=calc(g,tuple(mixed))
            if good:
                assert (b[v],c[v])==((e['bad1'],e['bad2']) if a=='wrong' else (e['truth'],e['two']))
            # true reads on direct descendants that became wrong relative to their clean counterpart
            kids=[w for w,_ in g.outgoing[u] if w!=v and w!=g.source]
            loss=sum(int(ctrl[w]==ex.distance[t+1,w] and p[w]!=ctrl[w]) for w in kids)
            put('active',seed=sd,task=k,**e,case=a,ok=int(good),B1=enc(b[v]),B2=enc(c[v]),
                donor=donor,du=enc(raw[u]),dd=enc(raw[donor]),M=int(p[v]),M2=int(q[v]),
                u1=int(p[u]),u2=int(q[u]),goal_u=int(ex.distance[t+1,u]),goal_u2=int(ex.distance[t+2,u]),
                other_kids=len(kids),new_wrong=loss,
                donor_h=dist(bank[t][0][2][i,u],bank[t][0][2][i,donor]),
                delta_h=dist(hidden[v],bank[t+1][0][2][i,v]),
                log1=score(logits,v,b[v]),log2=score(logits,v,c[v]),logtrue=score(logits,v,e['truth']))
    assert next(stream,None) is None

def run_time(m,sd,k):
    pool=[x for r in B[k] for x in r['site']['ex']]
    x,bank=rollout(m,pool,max(r['late'] for r in B[k])+2)
    todo=[]
    for i,r in enumerate(B[k]):
        u=r['u']
        for t in (r['early'],r['late']):
            for left in (0,1):
                l,h=2*i+left,2*i+1-left
                for j in (l,h):todo.append((t,l,h,u,u,j))
    stream=branch(m,x,bank,todo)
    for i,r in enumerate(B[k]):
        e=r['site']
        gs=list(map(graph,e['ex']))
        u,v=r['u'],r['v']
        for t in (r['early'],r['late']):
            states=[hard(g,bank[t][1][2*i+j]) for j,g in enumerate(gs)]
            local=all(same_local(g,states[j],e['Y'][j],v) for j,g in enumerate(gs))
            clean=all(bank[t+1][1][2*i+j,v]==e['Y'][j][v] for j in range(2))
            for left in (0,1):
                l,h=2*i+left,2*i+1-left
                y,z=e['Y'][left],e['Y'][1-left]
                mix=list(states[left]);mix[u]=states[1-left][u]
                for side,j in enumerate([left,1-left]):
                    p,q,logits,hidden=next(stream)
                    g=gs[j]
                    b,c=calc(g,tuple(mix))
                    if local:assert (mix[v],b[v],c[v])==(y[v],z[v],(y,z)[side][v])
                    put('timing',seed=sd,task=k,**{a:val for a,val in r.items() if a!='site'},t=t,left=left,side=side,
                        sign=z[v]-y[v],old=y[v],new=z[v],goal=e['Y'][j][v],ok=int(local),clean=int(clean),
                        B1=enc(b[v]),B2=enc(c[v]),M=int(p[v]),M2=int(q[v]),u1=int(p[u]),u2=int(q[u]),
                        goal_u=e['Y'][j][u],clean_v1=int(bank[t+1][1][2*i+j,v]),clean_v2=int(bank[t+2][1][2*i+j,v]),
                        donor_h=dist(bank[t][0][2][l,u],bank[t][0][2][h,u]),
                        delta_h=dist(hidden[v],bank[t+1][0][2][2*i+j,v]),
                        logold=score(logits,v,y[v]),lognew=score(logits,v,z[v]))
    assert next(stream,None) is None
for arm in ['C','D1','D2','D3']:
    for sd in [7,42,1234,2024,2025,2026,7777]:
        m=model(arm,sd)
        for k in pools:
            run_active(m,sd,k)
            run_time(m,sd,k)
        print(arm,sd,flush=True)
for name,tab in tables.items(): storage(name,tab)
