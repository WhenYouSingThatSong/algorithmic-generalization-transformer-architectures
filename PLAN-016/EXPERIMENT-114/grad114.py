"""First post-transplant round. Same graph denominators as experiment 103."""
from fixed import *
from audit import (design, groups, collate, transplant, distance_loss_per_node, F,
                   flatgrad, round_loss, time, sys)
from multiprocessing import get_context
import csv


def event(m,e,ref,first):
    block,ex,T,den,s=e
    assert [int(ex.seed),s.t,s.target,s.donor,T]==[ref[k] for k in ('graph','t','v','u','T')]
    j=s.t+1
    b=collate([ex]*2)
    def hook(t,d,r,h):
        if t==s.t:
            return transplant((d,r,h),torch.tensor([1]),torch.tensor([s.target]),torch.tensor([s.donor]))
    o=m(b.inputs,j,hook)[-1]
    eligible=b.inputs.valid & ~b.inputs.source
    truth,reach,parents=b.target(j)
    size,count=den[j]
    mask=eligible & reach
    loss=(distance_loss_per_node(o,truth,mask)/count+
          F.binary_cross_entropy_with_logits(o.reach_logit,reach.float(),reduction='none')*eligible/size-
          (1e-8+(o.pred_prob.float()*parents).sum(-1)).log()*mask/count)/T
    role=next(groups(ex,s,T))
    hold=role==1
    assert hold.sum().item()==ref['next']['groups'].get('hold',{}).get('n',0)
    diff=loss[1]-loss[0]
    full=diff.sum()
    removed=loss[1,hold].sum()
    ps=list(m.parameters())
    a=flatgrad(full,ps)
    drop=flatgrad(removed,ps) if hold.any() else torch.zeros_like(a)
    if first:
        alt=flatgrad(loss[1,~hold].sum()-loss[0].sum(),ps)
        torch.testing.assert_close(alt,a-drop,rtol=1e-4,atol=2e-6)
    return a,drop,int(hold.sum()),int((role==2).sum())


def run(sd,check=False):
    m,_=frozen(sd,'D3')
    hist=json.loads((ROOT/f'plan016-grad-103/{sd}-D.json').read_text())['cases']
    events=list(design())
    assert len(events)==len(hist)==256
    rows=[]
    start=time.time()
    for ib in range(1 if check else 32):
        a=b=0
        nh=nu=0
        for i in range(ib*8,ib*8+8):
            g,h,n,u=event(m,events[i],hist[i],i==ib*8)
            a=a+g
            b=b+h
            nh+=n
            nu+=u
        vals=[float(z.norm()) for z in (a,b,a-b)]
        assert all(torch.isfinite(x).all() for x in (a,b,a-b))
        cos=float(F.cosine_similarity(a,a-b,dim=0)) if min(vals[0],vals[-1]) else ''
        rows.append([sd,ib,8,nh,nu,*vals,cos])
    assert all(p.grad is None for p in m.parameters())
    if not check:
        with (Q/f'grad-{sd}.csv').open('x',newline='') as f:
            out=csv.writer(f,lineterminator='\n')
            out.writerow(['seed','block','events','hold','update','full_delta','removed','masked_delta','cosine'])
            out.writerows(rows)
    print(sd,len(rows),rows[0],round(time.time()-start,2),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='check':
        run(42,True)
    elif sys.argv[1]=='full':
        with get_context('fork').Pool(4) as p:
            p.map(run,SEEDS)
