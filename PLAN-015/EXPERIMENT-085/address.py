"""Exploratory last-layer attention test. Modify only the EQ query of calibrated layer 3 head 2."""
from common85 import *
import math
model,w,z=init('Poly',19,A)
cal=next(c for c in csv.DictReader(calpath.open()) if c['task']=='Poly' and c['seed']=='19')
assert (cal['layer'],cal['head'],cal['addr_offset'])==('3','2','0')
def run(data,x,y,h,p):
    L=len(x)
    b=[];peers=[]
    bad=p[:,:31]!=y[:,1:]
    first=np.where(bad,np.arange(1,32),32).min(1)
    rng=np.random.default_rng(856)
    for i,t in enumerate(first):
        if not 4<=t<=28 or p[i,t-1] in [y[i,t-1],y[i,t+1]]:continue
        kind='back' if p[i,t]==y[i,t+1] else ('follows' if (p[i,t-1]*x[i,t+1]+1)%11==p[i,t] else 'other')
        b.append((i,t,kind))
        # match t and multiplier, previous alignment, reference-change flag when available.
        sel=np.flatnonzero((first>t)&(x[:,t]==x[i,t])&((y[:,t]!=y[:,t-1])==(y[i,t]!=y[i,t-1])))
        if len(sel):peers.append((int(rng.choice(sel)),t,'normal'))
    assert len(b)==(120 if data=='old' else 248)
    pairs=b+peers
    i=np.array([v[0] for v in pairs]);t=np.array([v[1] for v in pairs])
    for d in [0,1]:
        r=t+d
        init=h[i,r-2]
        assert np.array_equal(advance(model,x[i],init),p[i[:,None],r[:,None]-1+np.arange(2)])
        # MR state after adding embeddings. Standard forward for all but a single head at EQ.
        a=torch.as_tensor(init)+model.embedding(torch.tensor(np.column_stack([x[i],np.full(len(i),model.eq)])))
        for block in model.blocks[:2]:a=block(a,None)
        last=model.blocks[2]
        B0,N,D0=a.shape
        q,k,v=last.qkv(last.attn_norm(a)).reshape(B0,N,3,2,D0//2).permute(2,0,3,1,4)
        probs=(q[:,1,-1:]@k[:,1].transpose(1,2)/math.sqrt(D0//2)).softmax(-1).squeeze(1)
        peak=probs.argmax(-1)
        rows=torch.arange(B0);target=torch.as_tensor(r)
        def get(we):
            def replace(mod,inp):
                f=inp[0].clone()
                f[:,-1,D0//2:]=(we[:,None,:]@v[:,1]).squeeze(1)
                return (f,)
            hook=last.proj.register_forward_pre_hook(replace)
            try:result=model.final_norm(last(a,None))
            finally:hook.remove()
            return result
        base=get(probs)
        assert np.array_equal(model.readout(base[:,-1]).argmax(-1).numpy(),p[i,r-1])
        assert np.max(np.abs(base.numpy()-h[i,r-1]))<1e-3
        for mode in ['baseline','exchange','force','prev','next']:
            we=probs.clone()
            if mode=='exchange':
                we[rows,peak]=probs[rows,target]
                we[rows,target]=probs[rows,peak]
            elif mode!='baseline':
                we.zero_();we[rows,target+{'force':0,'prev':-1,'next':1}[mode]]=1.
            assert torch.allclose(we.sum(1),torch.ones(B0))
            upd=get(we)
            pred=model.readout(upd[:,-1]).argmax(-1).numpy()
            # Exact unmodified non-EQ states are copied from the original trajectory.
            patched=h[i,r-1].copy();patched[:,-1]=upd[:,-1].numpy()
            later=advance(model,x[i],patched,1)[:,0]
            if mode=='baseline':assert np.array_equal(later,p[i,r])
            if mode=='exchange':assert np.all(pred[peak.numpy()==r]==p[i,r-1][peak.numpy()==r])
            for j,(_,_,kind) in enumerate(pairs):
                put('case',data=data,i=i[j],t=t[j],kind=kind,shift=d,mode=mode,peak=peak[j].item(),at=int(peak[j].item()==r[j]),
                    mass=probs[j,r[j]].item(),pred=pred[j],truth=y[i[j],r[j]],hit=int(pred[j]==y[i[j],r[j]]),
                    after=int(later[j]==y[i[j],r[j]+1]))
    print(data,len(b),len(peers))
run('old',z['x'],z['y'],z['h'],z['raw'])
X=np.random.default_rng(851216).integers(1,11,(512,32),dtype=np.int32).astype(np.int64)
H,P=roll(model,X,32)
run('fresh',X,trace(w,X),H,P)
for ds in ['old','fresh']:
    for shift in [0,1]:
        for kind in ['back','follows','other','normal','errors']:
            a=[r for r in tables['case'] if r['data']==ds and r['shift']==shift and (r['kind']!='normal' if kind=='errors' else r['kind']==kind)]
            for mode in ['baseline','exchange','force','prev','next']:
                sub=[r for r in a if r['mode']==mode]
                put('address',data=ds,shift=shift,kind=kind,mode=mode,N=len(sub),unique=len(set(r['i'] for r in sub)),
                    peak=sum(r['at'] for r in sub),mass=med([r['mass'] for r in sub]),hit=sum(r['hit'] for r in sub),
                    hit_when_peak=sum(r['hit']*r['at'] for r in sub),after=sum(r['after'] for r in sub))
flush()
