from common86 import *
p,pr=dataset()
pr=[r for r in pr if r['kind']=='main']
i,t=map(np.concatenate,zip(*(tuple(pairs(role,pr)) for role in ['peer','id'])))
def masked_cont(X,K,r):
    # Continue until nominal task output. No instructions beyond the one edit.
    n=len(r);Y=np.full((n,33),-1,dtype='int64')
    E=model.embedding(torch.tensor(np.column_stack([X,np.full(len(X),model.eq)])))
    U=K.clone()
    for a in range(int(r.min()),32):
        j=np.flatnonzero(r<=a)
        if not len(j):continue
        state=U[j]+E[j]
        for block in model.blocks:state=block(state,None)
        U[j]=model.final_norm(state)
        Y[j,a+1]=model.readout(U[j,-1]).argmax(-1).numpy()
    return Y
def batch(j):
    I=i[j];T=t[j];X=x[I];q=np.arange(len(j));h,P=roll(model,X,32)
    assert np.array_equal(P,p[I])
    for shift in [0,1]:
        R=T+shift
        a=capture_round(X,h[q,R-2])
        last=model.blocks[2]
        Q,K,V=last.qkv(last.attn_norm(a)).reshape(len(j),33,3,2,128).permute(2,0,3,1,4)
        probs=(Q[:,1,-1:]@K[:,1].transpose(1,2)/128**.5).softmax(-1)[:,0]
        peak=probs.argmax(-1).numpy()
        mass=probs[q,R].numpy()
        orig=torch.tensor(h[q,R-1])
        def eq(wt):
            def change(m,inp):
                u=inp[0].clone()
                u[:,-1,128:]=(wt[:,None,:]@V[:,1]).squeeze(1)
                return (u,)
            handle=last.proj.register_forward_pre_hook(change)
            try:return model.final_norm(last(a,None))
            finally:handle.remove()
        for mode in ['native','swap','force']:
            wt=probs.clone()
            if mode=='swap':
                wt[q,R]=probs[q,peak];wt[q,peak]=probs[q,R]
            elif mode=='force':
                wt.zero_();wt[q,R]=1.
            update=eq(wt)
            assert torch.allclose(wt.sum(-1),torch.ones(len(q)))
            assert torch.allclose(update[:,:-1],orig[:,:-1],rtol=1.e-4,atol=1.e-4)
            if mode=='native':assert (update-orig).abs().max()<.001
            live=orig.clone()
            # keep non-EQ unchanged bitwise, no-op where swap leaves weights unchanged
            if mode!='native':
                sel=np.flatnonzero(peak!=R) if mode=='swap' else q
                live[sel,-1]=update[sel,-1]
            assert torch.equal(live[:,:-1],orig[:,:-1])
            pred=model.readout(update[:,-1]).argmax(-1).numpy()
            if mode=='native':assert np.array_equal(pred,P[q,R-1])
            outp=masked_cont(X,live,R)
            outp[q,R]=pred
            for b,l in enumerate(j):
                u=R[b];g=I[b];pk=peak[b]
                if mode=='native' or (mode=='swap' and pk==u):assert np.array_equal(outp[b,u:],P[b,u-1:])
                put('raw',pair=l%len(pr),role='peer' if l<len(pr) else 'id',i=g,t=T[b],shift=shift,mode=mode,
                    location=('at' if pk==u else 'eq' if pk==32 else 'left' if pk<u else 'next' if pk==u+1 else 'ahead'),
                    peak=pk,mass=mass[b],pred=pred[b],hit=int(pred[b]==target[g,u]),
                    peak_match=int(pk<32 and pred[b]==y[g,pk]),back=int(pr[l%len(pr)]['back']),
                    answers=' '.join(map(str,outp[b,u:])))
for a in range(0,len(i),32):batch(np.arange(a,min(a+32,len(i))))
def hit(r):
    u=r['t']+r['shift']
    return np.array(list(map(int,r['answers'].split())))==target[r['i'],u:]
for role in ['id','peer']:
    for shift in [0,1]:
        pool=[r for r in tables['raw'] if r['role']==role and r['shift']==shift]
        for label in ['all','back','miss','at','eq','left','next','ahead','early','middle','late']:
            def keep(r):
                return dict(all=True,back=r['back'],miss=not r['back'],early=r['t']<20,middle=20<=r['t']<25,late=r['t']>=25).get(label,r['location']==label)
            base=[r for r in pool if r['mode']=='native' and keep(r)]
            if not base:continue
            for mode in ['native','swap','force']:
                sub=[r for r in pool if r['mode']==mode and keep(r)]
                assert [r['pair'] for r in base]==[r['pair'] for r in sub]
                for off in [0,1,2,-1]:
                    h0=np.array([hit(v)[off] for v in base])
                    h1=np.array([hit(v)[off] for v in sub])
                    put('score',role=role,shift=shift,group=label,mode=mode,offset=off,N=len(base),
                         hits=h1.sum(),gained=(h1&~h0).sum(),lost=(~h1&h0).sum(),peak_match=sum(v['peak_match'] for v in sub))
flush()
