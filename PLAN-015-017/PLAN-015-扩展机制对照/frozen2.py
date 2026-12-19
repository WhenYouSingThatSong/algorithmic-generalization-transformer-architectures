"""Single-thread E10 inference. Launch from server repository root. No training."""
from common import *
from time import monotonic
from collections import defaultdict
import os
torch.set_num_threads(1)
sitefile=here/'survey01/sites.csv'
assert sha(sitefile)=='9d3813c5660df757a71eae6963b378d4612835978453a2f3470257a0098ed205'
def readsites():
    with sitefile.open() as f:return [{k:(v if k in ('task','role','phase') else int(v)) for k,v in row.items()} for row in csv.DictReader(f)]
def ref(e,v,t):return int(e.distance[min(e.depth,t),v])
def incoming(e):
    return [[(int(i),int(w)) for i,w in zip(row,weights) if w] for row,weights in zip(e.neighbors,e.weights)]
def hardstep(e,I,y,v):
    if v==e.source:return int(e.base)
    return min((int(y[i])+w for i,w in I[v] if y[i]>=0),default=-1)
def oracle(e,I,y,v):
    one=hardstep(e,I,y,v)
    terms=[(hardstep(e,I,y,j),w) for j,w in I[v]]
    return one,min((a+w for a,w in terms if a>=0),default=-1)
def neighborhood(I,v):
    return sorted({v}|{i for i,w in I[v]}|{j for i,w in I[v] for j,z in I[i]})
def variant(e,u,k,d):
    w=e.weights.copy();assert 1<=int(w[u,k])+d<=5
    w[u,k]=int(w[u,k])+d
    return replace(e,weights=w)
def reference_check(G,R):
    for r in R:
        e=G[r['gid']];u,v,t=r['u'],r['v'],r['t']
        for slot,delta in [('a',r['sign']),('b',0)]:
            g=variant(e,u,r['i'+slot],r['d'+slot])
            y=np.where(e.distance[0]<0,10000,e.distance[0]).astype(int)
            for _ in range(t):
                y=np.where(g.weights>0,y[g.neighbors]+g.weights,10000).min(1);y[g.source]=g.base
            assert y[u]==r['U']+delta
        I=incoming(e);a=e.distance[min(t,e.depth)].copy()
        assert (a[u],a[r['same']],a[r['wrong']])==(r['U'],r['U'],r['U']+r['sign'])
        assert oracle(e,I,a,v)==(r['Y'],r['Z'])
        a[u]+=r['sign']
        assert oracle(e,I,a,v)==(r['one'],r['two'])
def rollout(M,L,T):
    x=collate(L).inputs;layout=M._layout(x);s=M.initial_state(x)
    for t in range(1,T+1):
        z=M._step(x,s,layout);s=z.state
        yield t,s,decision(z).numpy()
def evaluate(M,G,R,task,seed,arm,root):
    rows=[];groups=defaultdict(list)
    for r in R:groups[r['gid']].append(r)
    graphids=sorted(groups,key=lambda i:len(G[i].neighbors))
    ts=monotonic()
    for j in range(0,len(graphids),36):
        ids=graphids[j:j+36];L=[G[i] for i in ids]
        inc={i:incoming(G[i]) for i in ids}
        base={};post={};keys=defaultdict(list)
        for i in ids:
            for r in groups[i]:
                t,u=r['t'],r['u']
                for a in 'ab':keys[i,u,r['i'+a],r['d'+a]].append(t)
        for t,s,h in rollout(M,L,max(r['t'] for i in ids for r in groups[i])+2):
            for b,i in enumerate(ids):
                n=len(G[i].neighbors)
                ans=h[b,:n].copy();ans[G[i].source]=G[i].base
                post[i,t]=ans
                if any(r['t']==t for r in groups[i]):base[i,t]=tuple(z[b,:n].clone() for z in s)
        donor={};K=sorted(keys,key=lambda z:max(keys[z]))
        for l in range(0,len(K),24):
            B=K[l:l+24];J=[variant(G[i],u,k,d) for i,u,k,d in B]
            for t,s,h in rollout(M,J,max(max(keys[v]) for v in B)):
                for b,key in enumerate(B):
                    if t in keys[key]:
                        u=key[1];donor[key,t]=(tuple(z[b,u].clone() for z in s),int(h[b,u]))
        jobs=defaultdict(list)
        for i in ids:
            for r in groups[i]:jobs[i,r['t'],r['u'],r['sign'],r['same'],r['wrong']].append(r)
        # One transmission per (graph,round,parent,direction,donor set), possibly many children.
        JL=list(jobs)
        for l in range(0,len(JL),6):
            block=JL[l:l+6];X=collate([G[b[0]] for b in block for _ in range(5)]).inputs
            S=M.initial_state(X);details=[]
            for g,key in enumerate(block):
                i,t,u,sg,a,b=key;e=G[i];n=len(e.neighbors)
                r=jobs[key][0];raw=post[i,t];bs=base[i,t]
                choices=[(tuple(z[k] for z in bs),int(raw[k])) for k in (u,a,b)]
                choices.extend(donor[(i,u,r['i'+c],r['d'+c]),t] for c in 'ba')
                for ix,(state,pred) in enumerate(choices):
                    for z,m,vv in zip(S,bs,state):
                        z[g*5+ix,:n]=m;z[g*5+ix,u]=vv
                details.append([a[1] for a in choices])
            layout=M._layout(X);z=M._step(X,S,layout);w=M._step(X,z.state,layout)
            P=decision(z).numpy();Q=decision(w).numpy()
            assert torch.isfinite(z.distance_logits).all() and torch.isfinite(w.distance_logits).all()
            for g,key in enumerate(block):
                i,t,u,sg,a,b=key;e=G[i];n=len(e.neighbors);I=inc[i];raw=post[i,t]
                ix=g*5
                P[ix,e.source]=Q[ix,e.source]=e.base
                assert np.array_equal(P[ix,:n],post[i,t+1]) and np.array_equal(Q[ix,:n],post[i,t+2]),(i,t,u,'sham')
                ds=details[g];correct=ds==[ref(e,u,t)+d for d in (0,0,sg,0,sg)]
                for r in jobs[key]:
                    v=r['v'];local=all(raw[k]==ref(e,k,t) for k in neighborhood(I,v))
                    row=dict(sid=r['sid'],local=int(local),supply=int(correct),ok=int(local and correct),
                             clean=int(P[ix,v]==r['Y']),prior=int(raw[v]),U_next=ref(e,u,t+1))
                    for h,name in enumerate(('raw','same','wrong','edge0','edge1')):
                        mixed=raw.copy();mixed[u]=ds[h]
                        one,two=oracle(e,I,mixed,v)
                        if local and correct:assert (one,two)==((r['one'],r['two']) if h in (2,4) else (r['Y'],r['Z']))
                        row.update({name+'_'+k:int(value) for k,value in dict(msg=ds[h],B1=one,B2=two,
                           out=P[ix+h,v],second=Q[ix+h,v],parent=P[ix+h,u]).items()})
                    rows.append(row)
        if j%180==0:print(task,j,len(rows),round(monotonic()-ts,1),flush=True)
    assert sorted(r['sid'] for r in rows)==sorted(r['sid'] for r in R)
    save(root+'/'+task+'.csv',rows)
    print(task,'ok',len(rows),round(monotonic()-ts,1),flush=True)
if __name__=='__main__':
    import multiprocessing as mp
    R=readsites();test=sys.argv[2]=='test'
    data={}
    for task in tasks:
        G={int(e.seed):e for e in pool(task)}
        S=[r for r in R if r['task']==task]
        if test:
            take=sorted(G)[:(24 if task=='depth20' else 5)]
            S=[r for r in S if r['gid'] in take]
        reference_check(G,S)
        data[task]=(G,S)
        print('validated',task,len(G),len(S),flush=True)
    def work(arg):
        global arm
        arm,seed=arg;root=f'{arm}-{seed}';(out/root).mkdir()
        import common
        common.arm=arm
        M=model(arm,seed)
        save(root+'/weight.csv',tables['weights'][-1:])
        for task in tasks:evaluate(M,*data[task],task,seed,arm,root)
        return root
    if test:work(('C',7))
    else:
        with mp.get_context('fork').Pool(int(sys.argv[2]),maxtasksperchild=1) as p:
            for name in p.imap_unordered(work,[(a,s) for s in seeds for a in arms]):print('finished',name,flush=True)
