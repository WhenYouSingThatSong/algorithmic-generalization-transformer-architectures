"""Run from the server repository root. No optimizer, checkpoint writes or GPU.
python -B audit.py check
python -B grad.py smoke
python -B grad.py run
"""
from pathlib import Path
from collections import defaultdict
from random import Random
import hashlib, json, sys, time, math
import numpy as np
import torch
from torch.nn import functional as F
sys.path.insert(0, str(Path('PLAN-014').resolve()))
from stage1_model import LoopModel, ModelConfig, distance_loss_per_node, round_loss, distance_decision
from stage1_data import CachedGraphs, collate
from stage2_sites import sample
from stage2_transfer import transplant

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
SEEDS = (42,1234,7,2024,2025,2026,7777)
ROOT = Path("tmp")
DEST = Path(__file__).resolve().parent
REF = Path("PLAN-014/results-s2-d01")
GROUP = ('target','hold','update','other')
TRAIN = '22b16bdbf40534185feac85dd2e32aa3de2c86ba36fc9635389553abd0b9d07e'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(seed, arm):
    rel = f"seed-{seed}/done.json"
    assert sha(REF/rel)==json.loads((REF/"manifest.json").read_text())[rel]
    rec = json.loads((REF/rel).read_text())['checkpoints'][arm]
    folder = 'plan014-wide-full/C-cls' if arm=='C' else 'plan014-s2-d01/runs'
    path = ROOT/folder/f"seed-{seed}"/"last.pt"
    assert sha(path)==rec['sha256'] and rec['epoch']==10 and rec['seed']==seed
    ck = torch.load(path, weights_only=True,map_location="cpu")
    assert ck['split_payload_sha256']['train']==TRAIN and ck['seed']==seed and ck['epoch']==10
    assert (arm=='D') == ('intervention' in ck)
    cfg = ModelConfig(**ck['config'])
    assert cfg == ModelConfig("C","scalar_fourier",2,distance_head_type="classification")
    model = LoopModel(cfg)
    model.load_state_dict(ck["model"],strict=True)
    return model.eval(),rec['sha256']


def design():
    data = CachedGraphs(ROOT/"plan014-stage1-wide-cache","train",wide=True)
    assert data.meta["payload_sha256"]==TRAIN
    rng=Random("plan016-gradient-103-v1")
    ids=rng.sample(range(len(data)),32*32)
    for block in range(32):
        xs=[data[k] for k in ids[block*32:block*32+32]]
        full=collate(xs)
        T=int(full.depth.max())+rng.randint(2,6)
        # Exact per-head denominators for each original 32-graph reference batch.
        elig=full.inputs.valid & ~full.inputs.source
        den=[(int(elig.sum()),int((elig & full.target(j)[1]).sum())) for j in range(T+1)]
        for ex in xs[:8]:
            site=sample(ex.distance,ex.source,T,rng)
            assert site is not None
            yield block,ex,T,den,site


def groups(ex,s,T):
    """Pure one-hop reference with a single truth transplant, recomputed each round."""
    n=len(ex.neighbors)
    valid=np.arange(n)!=ex.source
    a=ex.neighbors
    d=ex.distance[s.t if s.t<ex.depth else ex.depth].astype(int)
    d[s.target]=d[s.donor]
    for t in range(s.t+1,T+1):
        p=d[a]
        d=np.where((a>=0)&(p>=0),p+ex.weights,100000).min(1)
        d[d==100000]=-1
        d[ex.source]=ex.base
        prev=ex.distance[min(t-1,ex.depth)]
        truth=ex.distance[min(t,ex.depth)]
        exposed=(d!=truth)&valid
        assert np.all((d>=0)==(truth>=0))
        if t==s.t+1:
            assert not exposed[s.target]
        role=np.full(n,3)
        role[exposed & (prev==truth)]=1
        role[exposed & (prev!=truth)]=2
        role[s.target]=0
        role[~valid]=-1
        yield torch.tensor(role)


def flatgrad(y,params):
    gs=torch.autograd.grad(y,params,retain_graph=True,allow_unused=True)
    return torch.cat([g.flatten() if g is not None else torch.zeros_like(p).flatten()
                      for g,p in zip(gs,params)])


def stats(g):
    norms={k:float(x.norm()) for k,x in g.items()}
    ans={k:n for k,n in norms.items()}
    for a,b in [('target','hold'),('target','update'),('hold','update')]:
        if norms.get(a,0)>1e-10 and norms.get(b,0)>1e-10:
            ans[a+'_'+b]=float(torch.dot(g[a],g[b]))/(norms[a]*norms[b])
    tot=sum(g.values())
    ans['total']=float(tot.norm())
    assert all(math.isfinite(y) for y in ans.values())
    return ans


def one(model,event,sums,debug=False):
    block,ex,T,den,s=event
    b=collate([ex]*3)
    x=b.inputs
    eligible=x.valid & ~x.source
    ps=list(model.parameters())
    def hook(t,d,r,h):
        if t!=s.t:
            return None
        assert not d.requires_grad and not r.requires_grad and h.requires_grad
        # Rows: unchanged, own detached state, detached donor. Other slots remain connected.
        return transplant((d,r,h),torch.tensor([1,2]),torch.tensor([s.target]*2),
                          torch.tensor([s.target,s.donor]))
    outs=model(x,T,hook)
    pred=distance_decision(outs[s.t-1])[0]
    ok=(pred==b.target(s.t)[0][0]) & (outs[s.t-1].reach_logit[0]>=0)
    meta=dict(block=block,graph=int(ex.seed),t=s.t,T=T,phase=s.phase,delta=s.delta,
              v=s.target,u=s.donor,pre_ok=bool(ok[s.target] and ok[s.donor]))
    terms=[]; roles=[]; errs=[]
    for j,role in enumerate(groups(ex,s,T),s.t+1):
        o=outs[j-1]
        truth,reached,parents=b.target(j)
        mask=eligible & reached
        size,count=den[j]
        parts=torch.stack([distance_loss_per_node(o,truth,mask)/count,
            F.binary_cross_entropy_with_logits(o.reach_logit,reached.float(),reduction="none")*eligible/size,
            -(1e-8+(o.pred_prob.float()*parents).sum(-1)).log()*mask/count],-1)/T
        if debug:
            torch.testing.assert_close(parts[0],parts[1],rtol=0,atol=0)
            eq=parts[:,:,0].sum()*count/mask.sum()+parts[:,:,1].sum()*size/eligible.sum()+parts[:,:,2].sum()*count/mask.sum()
            torch.testing.assert_close(eq*T,round_loss(o,x,b.target(j)),rtol=2e-5,atol=1e-7)
        wrong=(((o.reach_logit>=0)!=reached)|((distance_decision(o)!=truth)&reached))&eligible
        terms.append(parts)
        roles.append(role)
        errs.append(wrong)
    # [post rounds, branches, nodes, loss heads]
    vals=torch.stack(terms)
    assert torch.equal(vals[:,0],vals[:,1])
    labels=torch.stack(roles)
    errors=torch.stack(errs)
    for window,k in [('next',1),('all',len(terms))]:
        g={}; cut={}; out={}
        loss=vals[:k].transpose(1,2)
        for i,group in enumerate(GROUP):
            use=labels[:k]==i
            n=int(use.sum())
            if not n:
                continue
            sums_by_head=loss[use].sum(0)
            plain,stop,inj=sums_by_head.sum(-1)
            g[group]=flatgrad(inj-plain,ps)
            cut[group]=flatgrad(stop-plain,ps)
            out[group]=dict(n=n,loss=(sums_by_head[2]-sums_by_head[0]).detach().tolist(),
                            errors=errors[:k].transpose(1,2)[use].sum(0).tolist())
        value={key:g[key]-cut[key] for key in g}
        allg={'raw':g,'cut':cut}
        for which,grad in allg.items():
            for key,v in grad.items():
                addr=(window,which,key)
                if addr not in sums:
                    sums[addr]=v.clone()
                else:
                    sums[addr].add_(v)
        if debug:
            for idx,grad in [(2,g),(1,cut)]:
                direct=flatgrad(vals[:k,idx].sum()-vals[:k,0].sum(),ps)
                residual=(direct-sum(grad.values())).norm().item()
                assert residual < 2e-6+direct.norm().item()*1e-4, residual
        meta[window]=dict(groups=out,raw=stats(g),cut=stats(cut),value=stats(value))
    return meta


def subtotal(sums):
    res={}
    for w in ('next','all'):
        g={k:v for (win,mode,k),v in sums.items() if w==win and mode=='raw'}
        c={k:v for (win,mode,k),v in sums.items() if w==win and mode=='cut'}
        res[w]=dict(raw=stats(g),cut=stats(c),value=stats({k:g[k]-c[k] for k in g}))
    return res

def worker(seed,limit=256,arms="CD"):
    events=list(design())
    for a in arms:
        start=time.time()
        m,dig=load(seed,a)
        print(seed,a,dig,flush=True)
        if not limit:
            continue
        version=[p._version for p in m.parameters()]
        sums={}; batches=[]; cases=[]
        for i,e in enumerate(events[:limit]):
            cases.append(one(m,e,sums,debug=i==0 or limit<256))
            if (i+1)%8==0:
                batches.append(subtotal(sums))
                sums.clear()
            if (i+1)%64==0:
                print(seed,a,i+1,round(time.time()-start,1),flush=True)
        assert version==[p._version for p in m.parameters()] and all(p.grad is None for p in m.parameters())
        if limit==256:
            with (DEST/f"{seed}-{a}.json").open("x") as f:
                json.dump(dict(seed=seed,arm=a,sha=dig,cases=cases,batches=batches),f,allow_nan=False)
        else:
            print(cases[0],flush=True)
        print("done",seed,a,round(time.time()-start,2),flush=True)


if __name__=="__main__":
    if sys.argv[1]=='check':
        for seed in SEEDS:
            worker(seed,0)
    elif sys.argv[1]=='smoke':
        worker(42,4)
    elif sys.argv[1]=='run':
        import multiprocessing as mp
        with mp.get_context('fork').Pool(14) as pool:
            pool.starmap(worker, [(s,256,a) for s in SEEDS for a in 'CD'])
