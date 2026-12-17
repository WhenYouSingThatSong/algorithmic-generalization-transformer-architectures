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
    if event['exposed']=='0':continue
    task,seed,gid,stage=[event[k] for k in ('task','seed','gid','stage')]
    t,v,u,alt,sr=[int(event[k]) for k in ('t','child','parent','alt','upstream')]
    t-=1
    subset=pool[task,gid]
    P,Y,parents=subset[seed]
    j,w=parents[v]
    assert u in j and P[t+1,v]==int(event['pred'])
    peers=[]
    for other,(Q,Z,edges) in subset.items():
        if other==seed:continue
        assert np.array_equal(j,edges[v][0]) and np.array_equal(w,edges[v][1])
        assert np.array_equal(Y[t,j],Z[t,j]) and Y[t+1,v]==Z[t+1,v]
        if Q[t,v]!=P[t,v] or not np.array_equal(Q[t,j],Z[t,j]):continue
        peers.append(Q[t+1,v])
    ref=np.array(peers)
    follow=event['copied']=='1'
    # Recheck all incoming nodes at upstream return, and stability for next rounds.
    clean_return=follow and 0<sr<=5 and event['after']!='-1' and event['at']=='0' and np.array_equal(P[t+sr,j],Y[t+sr,j]) and Y[t+sr+1,v]==Y[t+1,v]
    full=follow and event['last']=='6'
    back=int(event['child_back'])
    relapsed=full and back>0 and (P[t+back:t+7,v]!=Y[t+1,v]).any()
    put('events',task=task,seed=seed,gid=gid,t=t+1,v=v,u=u,stage=stage,copied=int(follow),ok=int(event['ok']),
        peers=len(peers),base_hit=(ref==alt).mean() if peers else -1,base_ok=(ref==Y[t+1,v]).mean() if peers else -1,
        clean_return=int(clean_return),back_next=int(clean_return and event['after']=='1'),
        full=int(full),back=int(full and back>0),relapse=int(relapsed))
for key in ['task stage seed','task stage']:
    for g,S in groups(tables['events'],key.split()):
        sub=[v for v in S if v['peers']]
        put('matched',task=g['task'],stage=g['stage'],seed=g.get('seed','all'),N=len(S),matched=len(sub),
            graphs=len(set(v['gid'] for v in sub)),copy=sum(v['copied'] for v in sub),
            peer_copy_rate=np.mean([v['base_hit'] for v in sub]) if sub else '',correct=sum(v['ok'] for v in sub),
            peer_ok_rate=np.mean([v['base_ok'] for v in sub]) if sub else '',
            **{k:sum(v[k] for v in S) for k in ('clean_return','back_next','full','back','relapse')})
flush()
