from base import *
src=Path('tmp/plan015-c-083/graph/sources.csv')
assert sha(src)=='1011e3f620c5c5390d11110e0fe02f0b7e39516cf6d9a2aad049b68d570ec7c0'
counts=defaultdict(Counter)
raw=D/'graph/wrong.csv'
assert sha(raw)=='f1db88fc50cad98045b48d8f4642f1a8ea5dae4eaf032eec32570ca5efac3aa9'
pool=defaultdict(dict)
def case(tag,seed,gid,P,Y,H,parents,due):
    pool[tag,str(gid)][str(seed)]=P,Y,parents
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

for event in rows(raw):
    if event['copied']!='1':continue
    task,seed,gid,stage=[event[k] for k in ('task','seed','gid','stage')]
    t,v,u,alt,last=[int(event[k]) for k in ('t','child','parent','alt','last')]
    t-=1
    P,Y,parents=pool[task,gid][seed]
    j,w=parents[v]
    assert P[t+1,v]==alt
    common=dict(task=task,seed=seed,gid=gid,t=t+1,u=u,stage=stage,v=v)
    put('fan',**common)
    for lag in range(1,min(last,6)):
        k=t+lag
        if (P[t+1:k+1,v]==Y[t+1,v]).any() or (P[t+1:k,u]==Y[t,u]).any():break
        if not np.array_equal(Y[k,j],Y[t,j]):continue
        others=[a for a in j if a!=u]
        if not np.array_equal(P[k,others],Y[k,others]):continue
        if P[k,u]==Y[k,u]:state='restored'
        elif P[k,u]==P[t,u]:state='unchanged_error'
        else:continue
        put('risk',**common,lag=lag,state=state,recovered=int(P[k+1,v]==Y[k+1,v]),same=int(P[k+1,v]==alt))
    # Also retain truth-stable windows with incomplete follow-up, no assumption about later recovery.
    for lag in range(1,6):
        k=t+1+lag
        if lag>=last:break
        put('lag',**common,lag=lag,ever=int((P[t+2:k+1,v]==Y[t+1,v]).any()),now=int(P[k,v]==Y[t+1,v]))
for g,S in groups(tables['fan'],['task','stage']):
    vals=Counter((v['seed'],v['gid'],v['t'],v['u']) for v in S)
    put('spread',**g,edges=len(S),upstream=len(vals),multi=sum(k>1 for k in vals.values()),max_children=max(vals.values()))
for g,S in groups(tables['risk'],['task','stage','lag','state']):
    put('conditional',**g,N=len(S),graphs=len(set(v['gid'] for v in S)),seeds=len(set(v['seed'] for v in S)),recovered=sum(v['recovered'] for v in S),same=sum(v['same'] for v in S))
for g,S in groups(tables['lag'],['task','stage','lag']):
    put('history',**g,N=len(S),ever=sum(v['ever'] for v in S),now=sum(v['now'] for v in S))
flush()
