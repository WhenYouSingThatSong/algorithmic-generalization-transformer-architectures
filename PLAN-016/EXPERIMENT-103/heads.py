"""Next-round contribution of each supervised head. Run beside audit.py,
finish.py (or remote recover.py), and the completed per-event JSON."""
from audit import *
import csv
import multiprocessing as mp
try:
    from finish import Separate
except ImportError:
    from recover import Separate


def calc(m,e,orig):
    block,ex,T,den,s=e
    b=collate([ex]*3)
    x=b.inputs
    params=list(m.parameters())
    def hook(t,d,r,h):
        if t==s.t:
            return transplant((d,r,h),torch.tensor([1,2]),torch.tensor([s.target]*2),torch.tensor([s.target,s.donor]))
    net=Separate(m,ex) if orig.get("separate") else m
    j=s.t+1
    o=net(x,j,hook)[-1]
    truth,reached,parents=b.target(j)
    mask=x.valid & ~x.source
    area=mask & reached
    size,n=den[j]
    parts=torch.stack([distance_loss_per_node(o,truth,area)/n,
            F.binary_cross_entropy_with_logits(o.reach_logit,reached.float(),reduction="none")*mask/size,
            -(1e-8+(o.pred_prob.float()*parents).sum(-1)).log()*area/n],-1)/T
    assert torch.equal(parts[0],parts[1]) and ex.seed==orig['graph']
    labels=next(groups(ex,s,T))
    for i,key in enumerate(GROUP[:3]):
        use=labels==i
        if not use.any():
            continue
        ys=parts[:,use].sum(1)
        vectors=[flatgrad(y,params) for y in (ys[2]-ys[0]).unbind()]
        whole=sum(vectors)
        ref=orig['next']['raw'][key]
        error=abs(float(whole.norm())-ref)
        assert error<2e-6+ref*1e-4,(key,ex.seed,error)
        yield key,vectors,whole,error


def measure(pair):
    s,a=pair
    torch.set_num_threads(1)
    m,digest=load(s,a)
    v=[p._version for p in m.parameters()]
    src=json.loads((DEST/f'{s}-{a}.json').read_text())
    assert digest==src['sha']
    totals=defaultdict(lambda:np.zeros(10))
    err=0
    groupsums={}
    for i,(e,o) in enumerate(zip(design(),src['cases'],strict=True)):
        for key,vs,whole,delta in calc(m,e,o):
            err=max(err,delta)
            ns=[float(z.norm()) for z in vs+[whole]]
            totals[key][:6]+=np.array([1,*ns,int(ns[2]>ns[0])])
            for j,z in enumerate(vs+[whole]):
                if (key,j) in groupsums:
                    groupsums[key,j].add_(z)
                else:
                    groupsums[key,j]=z.clone()
        if (i+1)%8==0:
            for (key,j),vec in groupsums.items():
                totals[key][6+j]+=float(vec.norm())
            groupsums.clear()
    assert i==255 and v==[p._version for p in m.parameters()] and all(p.grad is None for p in m.parameters())
    rows=[]
    for key,ar in totals.items():
        check=sum(x['next']['raw'].get(key,0.) for x in src['batches'])/32
        assert abs(ar[9]/32-check)<2e-6+check*1e-4
        rows.append([s,a,key,int(ar[0]),*list(ar[1:5]/256),int(ar[5]),*list(ar[6:10]/32),err])
    print(s,a,err,flush=True)
    return rows


if __name__=="__main__":
    with mp.get_context('fork').Pool(14) as pool:
        allrows=pool.map(measure,[(s,a) for s in SEEDS for a in 'CD'])
    with (DEST/'heads.csv').open('x') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow('seed arm group present distance reach parent whole parent_larger batch_distance batch_reach batch_parent batch_whole max_residual'.split())
        for rr in allrows:
            writer.writerows(rr)
