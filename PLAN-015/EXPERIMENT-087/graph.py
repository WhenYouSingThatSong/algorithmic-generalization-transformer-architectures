from base import *
src=Path('tmp/plan015-c-083/graph/sources.csv')
assert sha(src)=='1011e3f620c5c5390d11110e0fe02f0b7e39516cf6d9a2aad049b68d570ec7c0'
counts=defaultdict(Counter)
# P,Y use zero-based indices for rounds 1..T. -1 is unreached in BF.
def case(tag,seed,gid,P,Y,H,parents,due):
    dag=tag=='DAG'
    T,n=P.shape
    assert P.shape==Y.shape
    def delay(t,v,j):
        for k in range(t+1,t+6):
            if k>=T:return 'short'
            if Y[k,v]!=Y[t+1,v]:return 'moved'
            if not np.array_equal(Y[k-1,j],Y[t,j]) or not np.array_equal(P[k-1,j],Y[t,j]):return 'input_changed'
            if P[k,v]==Y[k,v]:return str(k-t)
        return 'no5'
    for v,(j,w) in enumerate(parents):
        if not len(j):continue
        j=np.asarray(j,dtype=int)
        assert v not in j and len(j)==len(set(j))
        start=int(due[v])-2 if dag else 0
        A=P[:-1,j]; B0=Y[:-1,j];diff=A!=B0
        if dag:
            assert (B0.sum(1)%23==Y[1:,v]).all() and start>=0
            assert max(due[j])==due[v]-1
            candidate=A.sum(1)%23
            valid=((A>=0)&(A<23)).all(1)
            unique=np.ones(T-1,dtype=bool)
        else:
            C=np.where(B0<0,9999,B0+w)
            M=C.min(1)
            assert np.array_equal(np.where(M==9999,-1,M),Y[1:,v])
            unique=(C==M[:,None]).sum(1)==1
            candidate=np.where(A<0,9999,A+w).min(1)
            candidate[candidate==9999]=-1
            valid=np.ones(T-1,dtype=bool)
        prev=P[:-1,v];goal=Y[1:,v]
        # frontier is the child's due transition, or a change in Bellman reference
        update=(np.arange(T-1)==start) if dag else (Y[:-1,v]!=goal)
        clean=~diff.any(1)
        seen=set()
        for t in np.flatnonzero(update|~clean):
            if t<start:continue
            stage='update' if update[t] else 'hold'
            info=dict(task=tag,seed=seed,gid=gid,child=v,t=t+1,stage=stage)
            ct=counts[tag,seed,stage]
            if goal[t]<0:ct['unreached']+=1;continue
            if clean[t]:
                if not unique[t]:ct['tied_clean']+=1;continue
                status='already' if prev[t]==goal[t] else delay(t,v,j)
                put('clean',**info,status=status,truth=goal[t],before=prev[t],post=P[t+1,v])
                continue
            if diff[t].sum()!=1:ct['multiple']+=1;continue
            if not valid[t]:ct['invalid']+=1;continue
            if not unique[t]:ct['tied']+=1;continue
            if stage=='hold' and prev[t]!=goal[t]:ct['not_correct']+=1;continue
            if stage=='update' and prev[t]==goal[t]:ct['already']+=1;continue
            u=j[diff[t]][0];a=P[t,u];b=Y[t,u]
            if a<0 or b<0 or candidate[t]<0:ct['reach']+=1;continue
            if candidate[t]!=goal[t] and candidate[t]==prev[t]:ct['same_old']+=1;continue
            # only first eligible single-input discrepancy per child and stage
            if stage in seen:ct['later']+=1;continue
            seen.add(stage)
            z=candidate[t];post=P[t+1,v]
            affected=z!=goal[t]
            same=post==z and affected
            # follow a changed child up to five further rounds (constant endpoint truths)
            sr=cr=-1;stop='complete';last=0;at=-1;after=-1
            for k in range(t+1,t+7):
                if k>=T:stop='short';break
                if Y[k,u]!=b or Y[k,v]!=goal[t]:stop='moved';break
                last=k-t
                if P[k,u]==b and sr<0:sr=k-t;at=int(P[k,v]==goal[t])
                if P[k,v]==goal[t] and cr<0:cr=k-t
                if sr==k-t-1:after=int(P[k,v]==goal[t])
            fresh=t>0 and P[t-1,u]==Y[t-1,u] and Y[t-1,u]==b and (not dag or due[u]<=t)
            # is the upstream error consistent with one exact update of its own observed parents?
            jp,wp=parents[u];local='unknown'
            if len(jp) and t>0 and (not dag or due[u]<=t+1):
                vals=P[t-1,jp]
                if not dag or (vals<23).all():
                    gold=vals.sum()%23 if dag else np.where(vals<0,9999,vals+wp).min()
                    if gold==9999:gold=-1
                    local='consistent' if gold==a else 'conflict'
            put('wrong',**info,parent=u,source=a,correct=b,pred=post,old=prev[t],truth=goal[t],alt=z,
                exposed=int(affected),copied=int(same),ok=int(post==goal[t]),fresh=int(fresh),local=local,
                upstream=sr,child_back=cr,stop=stop,last=last,at=at,after=after)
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
for (tag,seed,stage),c in sorted(counts.items()):
    put('excluded',task=tag,seed=seed,stage=stage,**{k:c[k] for k in 'unreached tied_clean multiple invalid tied not_correct already reach same_old later'.split()})
for key in ['task seed','task']:
    for g,s in groups(tables['clean'],key.split()):
        c=Counter(r['status'] for r in s)
        put('adoption',task=g['task'],seed=g.get('seed','all'),N=len(s),
            **{'lag_'+k:c[k] for k in 'already 1 2 3 4 5 no5 short moved input_changed'.split()})
    for g,s in groups(tables['wrong'],(key+' stage exposed').split()):
        a=[v for v in s if v['copied']]
        b=[v for v in a if 0<v['upstream']<=5 and v['after']>=0]
        put('impact',task=g['task'],seed=g.get('seed','all'),stage=g['stage'],exposed=g['exposed'],N=len(s),
            graphs=len(set(v['gid'] for v in s)),copied=len(a),ok=sum(v['ok'] for v in s),
            new=sum(v['fresh'] for v in s),new_copy=sum(v['fresh'] for v in a),
            complete=sum(v['last']==6 for v in a),back5=sum(v['last']==6 and 0<v['child_back']<=6 for v in a),
            source_back=len(b),by_source=sum(0<v['child_back']<=v['upstream'] for v in b),
            still_wrong=sum(v['at']==0 for v in b),next_hit=sum(v['after']==1 and not v['at'] for v in b))
for g,s in groups(tables['wrong'],['task','stage','exposed','local']):
    put('local',**g,N=len(s),copied=sum(v['copied'] for v in s),ok=sum(v['ok'] for v in s))
flush()
