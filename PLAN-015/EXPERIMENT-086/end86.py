from common86 import *
p,pr=dataset()
event=[r['kind'] for r in readcsv(D/'base/episodes.csv')]
for start in range(0,len(p),32):
    ids=np.arange(start,start+32)
    X=x[ids]
    H,P=roll(model,X,32)
    assert np.array_equal(P,p[ids])
    last=model.blocks[2]
    def run(h,mode):
        a=capture_round(X,h)
        q,k,v=last.qkv(last.attn_norm(a)).reshape(len(ids),33,3,2,128).permute(2,0,3,1,4)
        probs=(q[:,1,-1:]@k[:,1].transpose(1,2)/128**.5).softmax(-1).squeeze(1)
        peak=probs.argmax(-1)
        rows=torch.arange(len(ids))
        wt=probs.clone()
        if mode=='swap':
            wt[rows,peak]=probs[:,31];wt[:,31]=probs[rows,peak]
        elif mode!='native':
            wt.zero_();wt[:,int(mode)]=1.
        def change(m,inp):
            u=inp[0].clone()
            u[:,-1,128:]=(wt[:,None,:]@v[:,1]).squeeze(1)
            return (u,)
        handle=last.proj.register_forward_pre_hook(change)
        try:new=model.final_norm(last(a,None))
        finally:handle.remove()
        return new.numpy(),model.readout(new[:,-1]).argmax(-1).numpy(),peak.numpy(),probs[:,31].numpy()
    for mode in ['native','swap','30','31','32']:
        a,b,c,e=run(H[:,29],mode)
        g,d,f,l=run(H[:,30],mode)
        H1=H[:,30].copy()
        H1[:,-1]=a[:,-1]
        post=advance(model,X,H1,1)[:,0]
        if mode=='native':
            assert np.array_equal(b,P[:,30]) and np.array_equal(d,P[:,31]) and np.array_equal(post,d)
        assert np.allclose(a[:,:-1],H[:,30,:-1],atol=.0001)
        assert np.allclose(g[:,:-1],H[:,31,:-1],atol=.0001)
        for j,i in enumerate(ids):
            put('cases',i=i,kind=event[i],mode=mode,p31=b[j],p32=d[j],after31=post[j],truth=y[i,31],peak31=c[j],peak32=f[j],mass31=e[j],mass32=l[j])
for group in ['all','main','early','late','rest']:
    for mode in ['native','swap','30','31','32']:
        S=[r for r in tables['cases'] if r['mode']==mode and (group=='all' or group==r['kind'] or group=='rest' and r['kind'] not in ['main','early','late'])]
        for name in ['p31','p32','after31']:
            step=30 if name=='p31' else 31
            g=np.array([r[name]==r['truth'] for r in S]);o=np.array([p[r['i'],step]==r['truth'] for r in S])
            put('summary',group=group,mode=mode,stage=name,N=len(S),original=o.sum(),hit=g.sum(),gained=(g&~o).sum(),lost=(~g&o).sum(),
                peak31=sum(r['peak31']==31 for r in S),peak32=sum(r['peak32']==31 for r in S))
flush()
