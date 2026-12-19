from common import *
def flat(h):return h.reshape(-1,h.shape[-1])
def label(q,d):return q['y'][:,q['r']+d]
def detail(tag,seed,v,u,key,head,lag,probed,K):
    # Historical reference (independent of newly fitted probes). No per-trajectory relabeling.
    q=v['z'];x=v['x'];y=v['y'];p=v['p'];h=q['h'][:,:,-1]
    d={'KG':1,'Poly':0,'FSC':0}[tag]
    rr=np.arange(1,32-d)
    idx=rr-1
    raw=p[:,idx]; ref=y[:,rr+d]; hits=raw==ref
    EQ=h[:,idx]
    # Decode the neighboring candidate states with independent target heads.
    T=flat(u['eq'])
    fits=ridge(T,np.hstack([one(label(u,j).ravel(),K) for j in (d-1,d,d+1)]),flat(EQ))
    guess=fits.reshape(256,len(rr),3,K).argmax(-1)
    lens=ridge(flat(u['log']),one(label(u,d).ravel(),K),flat(q['logits'][:,idx])).argmax(-1).reshape(hits.shape)
    groups=defaultdict(list)
    for i in range(256):
        j=next((k for k,b in enumerate(hits[i]) if not b),len(rr))
        if j<3 or j>=len(rr)-1:continue
        k=rr[j]+d
        if tag=='Poly':
            if j>=len(rr)-3 or p[i,j] in (y[i,k-1],y[i,k+1]):continue
            g='back' if hits[i,j+1] else ('follows' if p[i,j]<11 and ((p[i,j]*x[i,k+1]+1)%11==p[i,j+1]) else 'other')
        elif tag=='KG':
            g='previous' if p[i,j]==y[i,k-1] else 'other'
        else:g='offset0'
        pos=q['attention'][i,j].reshape(6,-1)[head].argmax()
        move=norm(h[i,j]-h[i,j-1])
        groups[g].append([hits[i,j+1],guess[i,j,1]==y[i,k],guess[i,j,1]==p[i,j],lens[i,j]==y[i,k],
                          guess[i,j,0]==y[i,k-1],guess[i,j,2]==y[i,k+1],pos==j+1+lag,move])
        if key['fit']==15:
            # Raw movement of EQ. The reference changes too, unlike stationary graph nodes.
            controls=hits[:,:j+1].all(1)&((ref[:,j]!=ref[:,j-1])==(ref[i,j]!=ref[i,j-1]))
            back=np.flatnonzero(hits[i,j+1:])+j+1
            t=back[0] if len(back) else None
            cmp=cos(h[i,j]-h[i,j-1],h[i,t]-h[i,j]) if t is not None else None
            normal=controls.copy()
            if t is not None:
                normal&=hits[:,:t+1].all(1)
                normal&=((ref[:,t]!=ref[:,j-1])==(ref[i,t]!=ref[i,j-1]))
            ins=norm(h[controls,j]-h[controls,j-1])
            bcos=med(cos(h[normal,j]-h[normal,j-1],h[normal,t]-h[normal,j])) if t is not None else ''
            put('seq_cases',task=tag,seed=seed,question=i,r=j+1,kind=g,ref=y[i,k],read=p[i,j],decoded=guess[i,j,1],
                decoded_next=guess[i,j,2],next_ref=y[i,k+1],next_read=p[i,j+1],pos=pos,move=move,
                peers=len(ins),control=med(ins),return_r=t+1 if t is not None else '',cos=cmp if cmp is not None else '',control_cos=bcos)
    for g,a in groups.items():
        b=np.array(a)
        put('seq_errors',**key,kind=g,N=len(b),back=int(b[:,0].sum()),ref=int(b[:,1].sum()),native=int(b[:,2].sum()),
            logits_ref=int(b[:,3].sum()),prev_ref=int(b[:,4].sum()),next_ref=int(b[:,5].sum()),position=int(b[:,6].sum()),move=med(b[:,7]))
    if key['fit']==15:
        for correct in (True,False):
            sel=(p[:,-1]==y[:,-1])==correct
            if not sel.any():continue
            for s,e in [(4,11),(12,19),(20,27)]:
                b=slice(s-1,e)
                pred=guess[sel,b,1];ok=hits[sel,b]
                peaks=q['attention'][sel,b].reshape(sel.sum(),e-s+1,6,-1)[:,:,head].argmax(-1)
                put('seq_time',task=tag,seed=seed,final=int(correct),start=s,questions=sel.sum(),total=ok.size,
                    read=ok.sum(),ref=(pred==ref[sel,b]).sum(),addr=(peaks==np.arange(s,e+1)+lag).sum())
