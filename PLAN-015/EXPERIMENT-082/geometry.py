from common import *
def triples(tag,seed,base):
    if tag=='DAG':
        for f in sorted((base/'dag').glob(f'DAG-{seed}-*.npz')):
            m,z=read(f)
            start=int(z['due'].max())-1
            pp=z['pred'][start:,:,3]
            yield (m['file'],m['weight'],z['h'][start:],z['logits'][start:],pp,z['y'],z['due']>1,
                   m['parents'],None,z['due'],start+1)
    else:
        f=base/'bf_full'/f'BF-{seed}-{tag}.npz'
        m,z=read(f,['src','valid','h','logits','pred','target','neighbors','weights','graph','depth','reach'])
        for i,d in enumerate(z['depth']):
            sl=slice(d-1,d+100)
            v=z['valid'][i]
            src=z['src'][i,v]
            y=z['target'][d,i,v].astype(int)
            pp=z['pred'][sl,i][:,v]
            p=np.where(pp[:,:,1]>0,pp[:,:,0].astype(int),-1)
            p[:,src]=y[src]
            par=[[int(u) for u,w in zip(adj,ws) if w>0] for adj,ws in zip(z['neighbors'][i,v],z['weights'][i,v])]
            yield (int(z['graph'][i]),m['weight'],z['h'][sl,i][:,v],z['logits'][sl,i][:,v],p,y,~src,
                   par,z['reach'][sl,i][:,v],np.zeros(v.sum()),int(d))
def geometry(cases,key):
    D=defaultdict(list)
    cnt=defaultdict(int)
    for gid,_,h,l,p,y,v,par,_,_,first_round in cases:
        ok=(p==y)
        T=len(p)
        first=np.where(ok,T,np.arange(T)[:,None]).min(0)
        # First shift starting from a correct state, with a five-round window in both directions.
        dh=h[1:]-h[:-1]
        moves=norm(dh)
        prob=soft(l)
        for u in np.flatnonzero(v&(first>=6)&(first<=T-6)):
            t=first[u]
            if p[t,u]<0 or (key['split']=='DAG' and p[t,u]>=23):continue
            ctr=v&(first>t+5)
            if not ctr.any():continue
            cnt['loss']+=1
            for dt in range(-5,6):
                r=t+dt
                flip=cos(dh[r-1,u],dh[r-2,u]) if r>1 else np.nan
                v0=med(cos(dh[r-1,ctr],dh[r-2,ctr])) if r>1 else ''
                D['loss',dt].append([moves[r-1,u],med(moves[r-1,ctr]),flip,
                   v0 if v0!='' else np.nan,prob[r,u,y[u]],med(prob[r,ctr,y[ctr]]),int(not ok[r,par[u]].all())])
            ret=np.where(ok[t+1:,u])[0]
            if not len(ret):continue
            r=t+1+ret[0]
            if r+3>=T:continue
            ctrl=v&(first>r+3)
            if not ctrl.any():continue
            # Choose control time and anchor identically. Shared endpoints alone can induce negative cosines.
            before=h[t-1];wrong=h[t];back=h[r]
            a=wrong-before; b=back-wrong
            bend=cos(a,b);dist=norm(back-before)
            a0=norm(a)
            valid=ctrl&np.isfinite(bend)
            if not valid.any() or not np.isfinite(bend[u]):continue
            ratio=dist/np.maximum(a0,1e-8)
            proj=-(b*a).sum(-1)/np.maximum(a0**2,1e-8)
            z='stays3' if ok[r+1:r+4,u].all() else 'relapse3'
            put('return_rows',**key,gid=gid,u=u,t=t+first_round,r=r+first_round,kind=z,n=valid.sum(),
                 angle=bend[u],angle_ctrl=med(bend[valid]),start=a0[u],start_ctrl=med(a0[valid]),
                 end=dist[u],end_ctrl=med(dist[valid]),ratio=ratio[u],ratio_ctrl=med(ratio[valid]),
                 projection=proj[u],control_proj=med(proj[valid]))
    for (group,dt),rows in D.items():
        a=np.array(rows)
        put('onset',**key,relative=dt,N=len(rows),move=med(a[:,0]),normal=med(a[:,1]),difference=med(a[:,0]-a[:,1]),
            direction=med(a[:,2]),normal_direction=med(a[:,3]),p=med(a[:,4]),normal_p=med(a[:,5]),parent_bad=int(a[:,6].sum()))
    for group in ('all','stays3','relapse3'):
        rows=[r for r in tables['return_rows'] if all(r[k]==v for k,v in key.items()) and (group=='all' or r['kind']==group)]
        f=lambda col:med([r[col] for r in rows])
        put('direction',**key,group=group,onset=cnt['loss'],N=len(rows),graphs=len(set(r['gid'] for r in rows)),reverse=sum(r['angle']<0 for r in rows),
            closer=sum(r['ratio']<1 for r in rows),angle=f('angle'),angle_ctrl=f('angle_ctrl'),ratio=f('ratio'),start=f('start'),
            end=f('end'),control_start=f('start_ctrl'),control_end=f('end_ctrl'),projection=f('projection'))
