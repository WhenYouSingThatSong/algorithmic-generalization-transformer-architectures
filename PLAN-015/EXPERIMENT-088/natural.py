from base import *
src=Path('tmp/plan015-c-083/graph/sources.csv')
assert sha(src)=='1011e3f620c5c5390d11110e0fe02f0b7e39516cf6d9a2aad049b68d570ec7c0'
raw=Path('tmp/plan015-c-087/graph/wrong.csv')
assert sha(raw)=='f1db88fc50cad98045b48d8f4642f1a8ea5dae4eaf032eec32570ca5efac3aa9'
lookup=defaultdict(list)
for e in rows(raw):
    if e['stage']=='hold' and e['exposed']=='1':lookup[e['task'],int(e['seed']),e['gid']].append(e)

def case(tag,seed,gid,P,Y,H,parents,due):
    dag=tag=='DAG'
    T,n=P.shape
    for v,(j,w) in enumerate(parents):
        if not len(j):continue
        j=np.array(j)
        start=int(due[v])-2 if dag else 0
        A=P[:-1,j];B0=Y[:-1,j]
        old=P[:-1,v];goal=Y[1:,v];post=P[1:,v]
        if dag:
            candidate=A.sum(1)%23
            unique=np.ones(T-1,bool)
            change=np.arange(T-1)==start
        else:
            M=np.where(B0<0,9999,B0+w)
            unique=(M==M.min(1,keepdims=True)).sum(1)==1
            candidate=np.where(A<0,9999,A+w).min(1)
            change=Y[:-1,v]!=goal
        # Denominator here is all clean-input opportunities, not first wrong input per node.
        clean=(A==B0).all(1)&unique&(goal>=0)&(np.arange(T-1)>=start)
        assert np.all(candidate[clean]==goal[clean])
        for role,sel in [('keep',~change&(old==goal)),('fix',~change&(old!=goal)&(old>=0)&(old<(23 if dag else 144))),
                         ('due',change&(old!=goal)),('early',change&(old==goal))]:
            ii=clean&sel
            put('node',task=tag,seed=seed,gid=gid,v=v,role=role,N=sum(ii),ok=sum(ii&(post==goal)),
                stay=sum(ii&(post==old)),numeric=sum(ii&(old>=0)&(old<(23 if dag else 144))))
    for e in lookup[tag,seed,str(gid)]:
        t,u,v,a,b,alt,truth,post=map(int,(e[k] for k in 't parent child source correct alt truth pred'.split()))
        t-=1
        assert P[t,u]==a and Y[t,u]==b and P[t,v]==truth and Y[t+1,v]==truth and P[t+1,v]==post
        j,w=parents[u]
        def calc(z):
            if z<0 or not len(j) or (dag and (due[u]>z+2 or (P[z,j]>=23).any())):return None
            if dag:return P[z,j].sum()%23
            val=np.where(P[z,j]<0,9999,P[z,j]+w).min()
            return val if val<9999 else -1
        def clue(d):return 'missing' if d is None else 'consistent' if d==a else 'conflict'
        prior,now=calc(t-1),calc(t)
        assert e['local']==clue(prior) or (e['local']=='unknown' and prior is None)
        history='short' if t<1 else 'truth_moved' if Y[t-1,u]!=b else 'new' if P[t-1,u]==b else 'repeat' if P[t-1,u]==a else 'different'
        clean3=t>=3 and (P[t-3:t,u]==Y[t-3:t,u]).all()
        dt=t+1-H
        phase='pre' if dt<0 else '0-5' if dt<=5 else '6-20' if dt<=20 else '21+'
        put('events',task=tag,seed=seed,gid=gid,t=t+1,u=u,v=v,phase=phase,dt=dt,
            history=history,clean3=int(clean3),delta=a-b,shift=alt-truth,mag=min(abs(a-b),3),sign=int(a>b),
            back=int(v in j),prior=clue(prior),current=clue(now),now_old=int(now==b),
            follow=int(post==alt),keep=int(post==truth),other=int(post not in (truth,alt)))
for line in rows(src):
    f=Path(line['file'])
    if not str(f).startswith('tmp/plan015-c-083/'):continue
    dag=f.name.startswith('DAG')
    m,z=read(f,'pred y due' if dag else 'graph depth src valid neighbors weights pred target reached')
    assert m['sha256']==line['digest'] and sha(f.with_suffix('.json'))==line['meta'] and m['weight']==line['model']
    if dag:
        p=z['pred'][:,:,3].astype(int)
        case('DAG',m['seed'],m['file'],p,np.broadcast_to(z['y'],p.shape),max(z['due']),[(j,None) for j in m['parents']],z['due'])
    else:
        for a,(gid,H) in enumerate(zip(z['graph'],z['depth'])):
            mask=z['valid'][a];source=z['src'][a,mask].astype(bool)
            assert np.all(np.flatnonzero(mask)==np.arange(mask.sum())) and source.sum()==1
            pred=z['pred'][:H+100,a][:,mask,:].astype(int)
            p=np.where(pred[:,:,1]>0,pred[:,:,0],-1)
            h=np.minimum(np.arange(1,len(p)+1),H)
            y=np.where(z['reached'][h,a][:,mask],z['target'][h,a][:,mask],-1).astype(int)
            p[:,source]=y[:,source]
            parents=[(adj[wt>0].tolist(),wt[wt>0].astype(int)) if not s else ([],None)
                     for s,adj,wt in zip(source,z['neighbors'][a,mask],z['weights'][a,mask])]
            case(m['split'],m['seed'],int(gid),p,y,H,parents,None)
assert len(tables['sources'])==62

for g,S in groups(tables.pop('node'),['task','seed','role']):
    put('normal',**g,**{k:sum(x[k] for x in S) for k in ('N','ok','stay','numeric')})
E=tables['events']
assert len(E)==1049
def nums(S):return {k:sum(x[k] for x in S) for k in ['follow','keep','other']}
for task in ['DAG','depth20','sparse']:
    R=[e for e in E if e['task']==task]
    if task=='sparse':
        assert [nums([v for v in R if v['prior']==k]) for k in ['consistent','conflict']]==[dict(follow=326,keep=9,other=1),dict(follow=241,keep=47,other=29)]
    for lab in ['prior','current']:
        for key in ['all','seed','gid','phase','history','delta','back','clean3','prior_current','now_old']:
            if key=='prior_current' and lab=='current':continue
            for g,S in groups(R,[lab]+([] if key=='all' else ['current'] if key=='prior_current' else [key])):
                put('strata',task=task,signal=lab,label=g[lab],variable=key,value=g.get('current' if key=='prior_current' else key,'-'),N=len(S),**nums(S))
        for keys in ['seed','gid','seed gid','phase','history','delta','shift','seed phase history clean3 delta shift','gid phase history delta shift','seed gid phase history delta shift','seed gid t','gid t u v','seed gid phase history delta shift current' if lab=='prior' else 'seed gid phase history delta shift prior']:
            total=Counter();buckets=0
            for _,S in groups(R,keys.split()):
                parts=[[v for v in S if v[lab]==k] for k in ('consistent','conflict')]
                wt=min(map(len,parts))
                if wt==0:continue
                buckets+=1;total['wt']+=wt
                for j,p in enumerate(parts):
                    total['n'+str(j)]+=len(p)
                    for field,x in nums(p).items():total[field+str(j)]+=wt*x/len(p)
            put('overlap',task=task,signal=lab,keys=keys,buckets=buckets,**{k:total[k] for k in 'wt n0 n1 follow0 follow1 keep0 keep1 other0 other1'.split()})
flush()
