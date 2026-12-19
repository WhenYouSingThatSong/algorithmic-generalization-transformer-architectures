from seqbase import *
f=D/'seq2/episodes.csv'
assert sha(f)=='daea66395bf7d458fe953edbe3fdc2d5e257aa753168a144deb5a831ded7d310'
# Follow-up only. Replay native trajectories from the same input list as 086.
def audit(tag):
    M,w,z,dev=source(tag)
    X,Y,H,P=[z[k] for k in ('x','y','h','raw')]
    poly=tag=='Poly';d=int(not poly)
    op=X-w.operator_offset
    T=w.transitions.numpy();Q=len(T)
    def pos(r):return r+1 if poly else 32
    R=np.arange(4,28)
    A=dev['h'][:,R-1,[pos(j) for j in R]];B=dev['y'][:,R+d]
    def readout(a):
        fn=fit(A[a].reshape(-1,256),B[a].ravel(),Q)
        return np.stack([fn(H[:,j-1,pos(j)]) for j in range(1,31)],1)
    U=readout(slice(None));L=readout(slice(0,128));V=readout(slice(128,None))
    ok=(U==L)&(L==V)&(U==Y[:,1+d:31+d])
    for e in rows(f):
        if e['task']!=tag:continue
        i,r,G,W,k=[int(e[a]) for a in ('i','r','G','W','progress')]
        assert Y[i,k]==G and 0<=W<Q and W!=G
        # Compare same suffix continuation against all other legal nonadjacent wrong starts.
        wrongs=np.setdiff1d(np.arange(Q),Y[i,k-1:k+2])
        assert W in wrongs and len(wrongs)>1
        path=T[wrongs,op[i,k+1]]
        path2=T[path,op[i,k+2]]
        cnt=(path==P[i,r])&(path2==P[i,r+1])
        assert int(cnt[wrongs==W][0])==int(e['wrong2'])
        put('nulls',task=tag,group=e['group'],n1=int(e['next_wrong']),n2=int(e['wrong2']),
            other1=((path==P[i,r])&(wrongs!=W)).sum()/(len(wrongs)-1),other2=(cnt&(wrongs!=W)).sum()/(len(wrongs)-1))
        if e['group']!='slot' and not int(e['wrong2']):continue
        cols=dict(task=tag,group=e['group'],i=i,r=r,G=G,W=W,native=e['native'],truth=e['original'],wrong=e['alternate'],
            probe_trace=' '.join(map(str,U[i,r-1:])),next_ok=int(e['next_ok']),slot2=int(e['slot_wrong2']),wrong2=int(e['wrong2']),
            at_return=int(e['back']),relapse=int(e['relapse']),terminal=int(e['end']),transfer=e['result'])
        # Match r and next multiplier in Poly, r and a different next relation in KG.
        valid=ok[:,r-4:r].all(1)&(np.arange(len(X))!=i)
        valid&=(op[:,k+1]==op[i,k+1]) if poly else (op[:,k+1]!=op[i,k+1])
        peers=np.flatnonzero(valid)
        donors=[np.flatnonzero(valid&(Y[:,k]==v)) for v in [G,W]]
        # No selection on future success. Same numbers of donors for true and alternate value.
        m=min(3,*map(len,donors))
        a0,a1,a2,a3=-1,-1,-1,-1
        if m:
            idx=np.concatenate([b[:m] for b in donors])
            hc=np.repeat(H[i:i+1,r-1],len(idx),axis=0)
            xc=np.repeat(X[i:i+1],len(idx),axis=0)
            assert (advance(M,xc,hc)==P[i,r:r+2]).all()
            hc[:,pos(r)]=H[idx,r-1,pos(r)]
            out0=advance(M,xc,hc)
            y0=Y[i,k+1:k+3]
            y1=np.array([path[wrongs==W][0],path2[wrongs==W][0]])
            a0=int((out0[:m,0]==y0[0]).sum());a1=int((out0[m:,0]==y1[0]).sum())
            a2=int((out0[:m]==y0).all(1).sum());a3=int((out0[m:]==y1).all(1).sum())
        put('exceptions',**cols,peers=len(peers),peers_next_ok=int((P[peers,r]==Y[peers,k+1]).sum()),peer_prefix_G=len(donors[0]),peer_prefix_W=len(donors[1]),
            pairs=m,restore1=a0,divert1=a1,restore2=a2,divert2=a3)
    if not poly:
        for offset in [0,1]:
            ref=Y[:,4+offset:28+offset]
            hits=(P[:,3:27]==ref).sum(1)
            put('alignment',task=tag,offset=offset,N=len(X),perfect=int((hits==24).sum()),atleast22=int((hits>=22).sum()),median=med(hits),case122=hits[122])
for tag in ['KG','Poly']:audit(tag)
for g,s in groups(tables['nulls'],['task','group']):
    put('specificity',**g,N=len(s),**{k:sum(v[k] for v in s) for k in ('n1','n2','other1','other2')})
for g,s in groups(tables['exceptions'],['task','group']):
    use=[e for e in s if e['pairs']>0]
    put('paired',**g,N=len(s),natural_next=sum(e['next_ok'] for e in s),
        peer_mean=np.mean([e['peers_next_ok']/e['peers'] for e in s if e['peers']]),matched=len(use),
        **{k:sum(v[k] for v in use) for k in ('pairs','next_ok','restore1','divert1','restore2','divert2')})
flush()
