"""Partial derivative with respect to zero log self-odds offsets, one for each layer.
No weight gradients. All prior activations, including h, are held fixed.
"""
from bridge import *
def trial(job):
    seed,arm=job
    m,_=load(seed,arm)
    m.requires_grad_(False)
    versions=[p._version for p in m.parameters()]
    events=list(design())
    result=[]
    for block in range(32):
        batch=events[8*block:8*block+8]
        sizes=batch[0][3]; T=batch[0][2]
        assert all(e[0]==block and e[3]==sizes and e[2]==T for e in batch)
        b=collate([e[1] for e in batch])
        x=b.inputs
        layout=m._layout(x)
        state=m.initial_state(x)
        states=[]
        for _ in range(max(e[-1].t for e in batch)):
            state=m._step(x,state,layout).state
            states.append(state)
        times=torch.tensor([e[-1].t for e in batch])
        pre=tuple(choose(s,times) for s in zip(*states))
        v,u=torch.tensor([(e[-1].target,e[-1].donor) for e in batch]).T
        post=transplant(pre,torch.arange(8),v,u)
        labels=b.target(times+1)
        tr,reach,parent=labels
        roles=torch.nn.utils.rnn.pad_sequence([next(groups(e,s,T)) for _,e,_,_,s in batch],batch_first=True,padding_value=-1)
        den=torch.tensor([sizes[int(t)+1] for t in times])
        def forward(offset):
            def adjust(i):
                def scale(mod,args,z):
                    return torch.cat([z[:1]+offset[i],z[1:]],dim=0)
                return scale
            handles=[l.edge_score.register_forward_hook(adjust(i)) for i,l in enumerate(m.layers)]
            def loss(st):
                o=m._step(x,st,layout)
                d=distance_loss_per_node(o,tr,reach)/den[:,1,None]
                p=-(1e-8+(o.pred_prob*parent).sum(-1)).log()*reach/den[:,1,None]
                r=F.binary_cross_entropy_with_logits(o.reach_logit,reach.float(),reduction="none")/den[:,0,None]
                return torch.stack([d,p,r],-1)/T
            try:return loss(post)-loss(pre)
            finally:
                for handle in handles:handle.remove()
        offset=torch.zeros(2,requires_grad=True)
        diff=forward(offset)
        for j,role in enumerate(GROUP[:3]):
            mask=roles==j
            if not mask.any():continue
            byhead=diff[mask].sum(0)
            grads=torch.stack([torch.autograd.grad(z,offset,retain_graph=True)[0] for z in byhead])
            assert torch.isfinite(grads).all()
            if block==0 and j==0:
                for i in range(2):
                    h=torch.eye(2)[i]*.001
                    fd=(forward(h)[mask].sum()-forward(-h)[mask].sum())/.002
                    torch.testing.assert_close(fd,grads[:,i].sum(),atol=2e-5,rtol=.05)
            for i in range(2):
                result.append(dict(seed=seed,arm=arm,block=block,role=role,n=int(mask.sum()),layer=i+1,
                    distance=float(grads[0,i]),parent=float(grads[1,i]),reach=float(grads[2,i]),total=float(grads[:,i].sum())))
    assert versions==[p._version for p in m.parameters()] and all(p.grad is None for p in m.parameters())
    write(f"slope-{arm}-{seed}",result)
    print(arm,seed,len(result),flush=True)
if __name__=="__main__":
    with get_context("fork").Pool(2) as pool:pool.map(trial,[(s,a) for s in SEEDS for a in "CD"])
