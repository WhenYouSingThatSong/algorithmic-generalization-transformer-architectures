from seqbase import *
def run(tag):
    poly=tag=='Poly';d=int(not poly)
    M,w,z,dev=source(tag)
    T=w.transitions.numpy()
    n=len(T)
    x,y,h,p=[z[k] for k in ('x','y','h','raw')]
    a,b,g,q=[dev[k] for k in ('x','y','h','raw')]
    assert np.array_equal(trace(w,a),b)
    if poly:assert np.all(y[:,1:]==(y[:,:-1]*x[:,1:]+1)%11)
    U=x-w.operator_offset;V=a-w.operator_offset
    assert np.all(np.sort(T[:,np.unique(U[:,1:])],axis=0)==np.arange(n)[:,None])
    print(tag,n,x.shape,flush=True)
    R=np.arange(4,28)
    def slot(r):return r+1 if poly else 32
    X=g[:,R-1,[slot(t) for t in R]];Y=b[:,R+d]
    def decode(j):
        f=fit(X[j].reshape(-1,256),Y[j].ravel(),n)
        return np.stack([f(h[:,r-1,slot(r)]) for r in range(1,31)],1)
    pro=decode(slice(None));l=decode(slice(0,128));r2=decode(slice(128,None))
    agree=(l==pro)&(r2==pro)
    for r in range(1,31):
        truth=y[:,r+d];pp=p[:,r-1];ok=agree[:,r-1];k=pro[:,r-1]
        put('calibration',task=tag,r=r,N=len(x),native=sum(pp==truth),prev=sum(pp==y[:,r+d-1]),probe=sum(k==truth),agree=sum(ok),agree_hit=sum(ok&(k==truth)))
    data=[];info=Counter()
    for group,S in [('first',p),('recent',p),('slot',pro)]:
        for i in range(len(x)):
            hit=S[i,:30]==y[i,1+d:31+d]
            reason='no_window'
            for r in range(4,29-d):
                k=r+d
                if hit[r-1] or not hit[(0 if group=='first' else r-4):r-1].all():continue
                W=S[i,r-1];G=y[i,k]
                if W<0 or W>=n:reason='invalid'
                elif W in (y[i,k-1],y[i,k+1]):reason='adjacent'
                elif group=='slot' and not agree[i,r-4:r].all():reason='uncertain'
                else:reason='keep'
                if reason!='keep':
                    if group=='first':break
                    continue
                seq=[W]
                for u in range(k+1,32):seq.append(T[seq[-1],U[i,u]])
                assert np.all(np.array(seq)!=y[i,k:])
                def label(v):return 'true' if v==G else 'wrong' if v==W else 'other'
                follow=p[i,r:31-d];yy=y[i,k+1:]
                assert len(follow)>=3
                path=follow==seq[1:];right=follow==yy
                back=np.flatnonzero(right)
                fb=back[0]+1 if len(back) else -1
                row=dict(task=tag,group=group,i=i,r=r,k=k,G=G,W=W,eq=label(p[i,r-1]),
                    probe=label(pro[i,r-1]) if agree[i,r-1] else 'uncertain',
                    next_ok=int(right[0]),next_wrong=int(path[0]),wrong2=int(path[:2].all()),
                    wrong2_then_right=int(path[:2].all() and right[2]),back=fb,
                    relapse=int(fb>0 and not right[fb:].all()),end=int(p[i,31]==y[i,31]),
                    slot_wrong2=int((pro[i,r:r+2]==seq[1:3]).all() and agree[i,r:r+2].all()),
                    alias2=int(any(seq[j] in (y[i,k+j-1],y[i,k+j+1]) for j in (1,2))),
                    native=' '.join(map(str,p[i,r-1:31-d])),original=' '.join(map(str,y[i,k:])),alternate=' '.join(map(str,seq)))
                data.append(row);break
            info[group,reason]+=1
    for (group,reason),N in sorted(info.items()):put('coverage',task=tag,group=group,reason=reason,N=N)
    if poly:assert info['first','keep']==938
    print(info,flush=True)
    # Independent dev receivers. Match the next multiplier for Poly, change the relation for KG.
    # Two normal dev senders per receiver would bias coverage. Use a single different-valued control.
    pairs=[];cache={}
    for j,e in enumerate(data):
        i,r,k,G,W=[e[v] for v in ('i','r','k','G','W')]
        key=i,r,G,W
        if key in cache:continue
        cache[key]=[]
        normal=(q[:,r-3:r+1]==b[:,k-2:k+2]).all(1)
        same=V[:,k+1]==U[i,k+1]
        rec=np.flatnonzero(normal&(same if poly else ~same)&(b[:,k]!=G)&(b[:,k]!=W))
        for u in rec:
            donors=np.flatnonzero(normal&(V[:,k+1]==V[u,k+1] if poly else V[:,k+1]!=V[u,k+1])&(b[:,k]!=b[u,k]))
            if not len(donors):continue
            v=donors[0]
            cache[key].append(len(pairs));pairs.append((i,r,k,G,W,u,v))
            if len(cache[key])==3:break
    print('transplants',len(pairs),flush=True)
    trans=[]
    for start in range(0,len(pairs),32):
        i,r,k,G,W,u,v=np.array(pairs[start:start+32]).T
        J=np.arange(len(r));pos=np.array([slot(t) for t in r])
        H=g[u,r-1].copy()
        def nxt(H):return advance(M,a[u],H,1)[:,0]
        assert np.array_equal(nxt(H),q[u,r])
        assert np.array_equal(advance(M,x[i],h[i,r-1],1)[:,0],p[i,r])
        N=H.copy();N[J,pos]=g[v,r-1,pos]
        ctrl=nxt(N)==T[b[v,k],V[u,k+1]]
        H[J,pos]=h[i,r-1,pos]
        Z=nxt(H)
        for m in range(len(r)):
            trans.append((int(ctrl[m]),int(Z[m]==T[G[m],V[u[m],k[m]+1]]),int(Z[m]==T[W[m],V[u[m],k[m]+1]])))
            put('pairs',task=tag,i=i[m],r=r[m],G=G[m],W=W[m],receiver=u[m],control=v[m],read=Z[m],ctrl=trans[-1][0],true=trans[-1][1],wrong=trans[-1][2])
    for e in data:
        key=tuple(e[v] for v in ('i','r','G','W'))
        tr=[trans[j] for j in cache[key]]
        nc,nt,nw=np.sum(tr,axis=0) if tr else (0,0,0)
        result='short' if len(tr)<3 else 'control_fail' if nc<2 else 'true' if nt>=2 else 'wrong' if nw>=2 else 'unclear'
        e['progress']=e.pop('k')
        put('episodes',**e,receivers=len(tr),nc=nc,nt=nt,nw=nw,result=result)
for tag in ('KG','Poly'):run(tag)
for level in ['','result','probe','eq','result probe']:
    for g,S in groups(tables['episodes'],('task group '+level).split()):
        A=[v for v in S if v['wrong2']]
        put('outcome',task=g['task'],group=g['group'],result=g.get('result','all'),probe=g.get('probe','all'),eq=g.get('eq','all'),N=len(S),
            **{k:sum(v[k] for v in S) for k in 'next_ok next_wrong wrong2 wrong2_then_right slot_wrong2 end'.split()},
            clear2=sum(1-v['alias2'] for v in A),both2=sum(v['slot_wrong2'] for v in A),after2=sum(v['back']>0 for v in A),relapse=sum(v['relapse'] for v in A),
            controls=sum(v['nc'] for v in S),trials=sum(v['receivers'] for v in S))
flush()
