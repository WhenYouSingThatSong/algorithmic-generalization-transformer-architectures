"""BFS task adapter using new/Simtransformer's unchanged TransformerEncoder.

A: discrete supervised pi/reach state; B: A plus field replacement training;
C: continuous supervised pi/reach probabilities plus Gaussian-logit corruption.
This is a CLRS adaptation, not a claim of exact paper reproduction.
"""
import argparse
import json
import os
import time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import clrs
from clrs_bfs_recursive_train import cfg
from Simtransformer.simtransformer.model_base import TransformerEncoder


def fields(ps):
    return {p.name: np.asarray(p.data) for p in ps}


def unpack(b, device):
    x, h, y = fields(b.features.inputs), fields(b.features.hints), fields(b.outputs)
    cv = lambda a, dtype=torch.float32: torch.as_tensor(np.array(a, copy=True), dtype=dtype, device=device)
    lengths = cv(b.features.lengths, torch.long)
    pi = cv(h['pi_h'], torch.long)
    reach = cv(h['reach_h'])
    out = cv(y['pi'], torch.long)
    idx = torch.arange(out.shape[0], device=device)
    assert torch.equal(pi[lengths-1, idx], out), 'valid last hint differs from output'
    return {'s': cv(x['s']), 'pos': cv(x['pos']), 'adj': cv(x['adj']),
            'pi': pi, 'reach': reach, 'lengths': lengths, 'out': out,
            'final_reach': reach[lengths-1, idx]}


class Model(nn.Module):
    def __init__(self, group, hidden=128):
        super().__init__()
        self.group = group
        self.hidden = hidden
        # All trainable dimensions are independent of graph size.
        self.node = nn.Linear(5, hidden)
        self.input = nn.Linear(3*hidden+2, hidden)
        conf = cfg(128, hidden, 2, 8)
        conf.resid_pdrop = 0.
        conf.attn_pdrop = 0.
        self.enc = TransformerEncoder(conf)
        self.q = nn.Linear(hidden, hidden)
        self.k = nn.Linear(hidden, hidden)
        self.edge_bias = nn.Linear(3, 1)
        self.reach_head = nn.Linear(hidden, 1)

    def initial(self, b):
        batch, n = b['s'].shape
        return torch.eye(n, device=b['s'].device)[None].expand(batch,-1,-1), b['s']

    def encode_state(self, pl, rl):
        p, r = pl.softmax(-1), rl.sigmoid()
        if self.group in ('A','B'):
            # Straight-through discretization; forward state is exactly categorical.
            hard = F.one_hot(p.argmax(-1), p.shape[-1]).float()
            p = p + (hard-p).detach()
            r = r + ((r > .5).float()-r).detach()
        return p, r

    def corrupt(self, state, rate, force=False):
        p, r = state
        if not rate or (self.group == 'A' and not force):
            return p, r
        mask = torch.rand_like(r) < rate
        if self.group in ('A','B'):
            n = p.shape[-1]
            # Guaranteed different legal pointer, rather than occasionally same VALUE.
            replacement = (p.argmax(-1)+torch.randint(1,n,r.shape,device=r.device)) % n
            p = torch.where(mask[...,None], F.one_hot(replacement,n).float(), p)
            r = torch.where(torch.rand_like(r)<rate, 1-r, r)
        else:
            noisy = (p.clamp_min(1e-5).log()+torch.randn_like(p)).softmax(-1)
            p = torch.where(mask[...,None], noisy, p)
            noisy_r = (torch.logit(r.clamp(1e-5,1-1e-5))+torch.randn_like(r)).sigmoid()
            r = torch.where(torch.rand_like(r)<rate, noisy_r, r)
        return p, r

    def step(self, b, state):
        p, r = state
        adj, s, pos = b['adj'], b['s'], b['pos']
        n = s.shape[-1]
        eye = torch.eye(n,device=s.device)[None].expand(s.shape[0],-1,-1)
        deg = adj.sum(-1).clamp_min(1)
        base = self.node(torch.stack((s,pos,r,deg/n,torch.diagonal(p,dim1=-2,dim2=-1)), -1))
        neighbors = adj @ base / deg[...,None]
        parent = p @ base
        z = self.enc(self.input(torch.cat((base,neighbors,parent,r[...,None],s[...,None]),-1)))
        pl = self.q(z) @ self.k(z).transpose(-1,-2) / self.hidden**.5
        pl = pl + self.edge_bias(torch.stack((adj,eye,p),-1)).squeeze(-1)
        rl = self.reach_head(z).squeeze(-1)
        return pl, rl


def loss_fn(pl, rl, y, r):
    return F.cross_entropy(pl.flatten(0,1),y.flatten()) + F.binary_cross_entropy_with_logits(rl,r)


def train_loss(m,b,rate):
    state = m.initial(b)
    idx = torch.arange(b['s'].shape[0], device=b['s'].device)
    loss = 0
    # Each sample's final VALID state is absorbing; padding is never a label.
    steps = int(b['lengths'].max()) + 1
    for t in range(1,steps+1):
        target_t = torch.minimum(b['lengths']-1, torch.full_like(b['lengths'],t))
        y, r = b['pi'][target_t,idx], b['reach'][target_t,idx]
        pl, rl = m.step(b,state)
        loss = loss + loss_fn(pl,rl,y,r)
        state = m.encode_state(pl,rl)
    loss = loss/steps
    if m.group != 'A':
        # Auxiliary corruption-recovery transition from a known clean algorithm state.
        t = (torch.rand_like(b['lengths'].float()) * b['lengths']).long()
        target_t = torch.minimum(t+1,b['lengths']-1)
        clean = (F.one_hot(b['pi'][t,idx],b['s'].shape[-1]).float(), b['reach'][t,idx])
        pl, rl = m.step(b,m.corrupt(clean,rate))
        loss = loss + loss_fn(pl,rl,b['pi'][target_t,idx],b['reach'][target_t,idx])
    return loss


@torch.no_grad()
def evaluate(m, data, rate=0., fractions=(.5,1.,2.)):
    m.eval()
    totals = {}
    recovery = [0,0]
    for b in data:
        n = b['s'].shape[-1]
        budgets = sorted(set(max(1,int(n*f)) for f in fractions))
        state = m.initial(b)
        clean_pi = None
        before_good = None
        for t in range(1,max(budgets)+1):
            if rate and t == max(1,n//2):
                before_good = (state[0].argmax(-1)==b['out']).all(-1) & ((state[1]>.5)==(b['final_reach']>.5)).all(-1)
                old = state
                state = m.corrupt(state,rate,force=True)
                affected = (state[0].argmax(-1)!=old[0].argmax(-1)).any(-1) | ((state[1]>.5)!=(old[1]>.5)).any(-1)
                before_good = before_good & affected
            pl, rl = m.step(b,state)
            state = m.encode_state(pl,rl)
            if t in budgets:
                eq = pl.argmax(-1)==b['out']
                re = (rl>0)==(b['final_reach']>.5)
                joint = eq.all(-1)&re.all(-1)
                row = totals.setdefault(t,[0,0,0,0,0,0])
                vals = [int(eq.sum()),int(eq.all(-1).sum()),int(re.sum()),int(joint.sum()),eq.numel(),eq.shape[0]]
                for i,v in enumerate(vals): row[i]+=v
                if t == max(budgets) and before_good is not None:
                    recovery[0]+=int((before_good&joint).sum()); recovery[1]+=int(before_good.sum())
    rows=[]
    for t,(node,graph,reach,joint,nodes,graphs) in totals.items():
        rows.append({'loops':t,'node_acc':node/nodes,'graph_acc':graph/graphs,'reach_acc':reach/nodes,'joint_graph_acc':joint/graphs,'graphs':graphs,'corrupt':rate})
    return {'budgets':rows,'recovery_successes':recovery[0],'recovery_eligible':recovery[1],
            'conditional_recovery_rate':recovery[0]/recovery[1] if recovery[1] else None}


def dataset(n,seed,count,bs,device):
    sampler,_=clrs.build_sampler('bfs',seed=seed,num_samples=count,length=n)
    return [unpack(sampler.next(min(bs,count-i)),device) for i in range(0,count,bs)]


def smoke(device):
    for group in 'ABC':
        m=Model(group).to(device)
        b=dataset(8,42,4,4,device)[0]
        m.train(); loss=train_loss(m,b,.2); loss.backward()
        assert torch.isfinite(loss)
        for n in [8,16,32,64]:
            b=dataset(n,43,2,2,device)[0]
            result=evaluate(m,[b],.5,fractions=(.125,))
            assert result['budgets'][0]['graphs']==2
        state=m.initial(b); corrupt=m.corrupt(state,1.,force=True)
        assert not torch.equal(state[0],corrupt[0])
        print(json.dumps({'smoke':group,'loss':float(loss.detach()),'sizes':[8,16,32,64]}),flush=True)
    print('SMOKE_PASS',flush=True)


def main(a):
    torch.set_num_threads(2)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    if a.smoke:
        smoke(device); return
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    m=Model(a.group).to(device)
    optimizer=torch.optim.AdamW(m.parameters(),lr=3e-4)
    train,_=clrs.build_sampler('bfs',seed=a.seed,num_samples=a.steps*a.bs,length=a.n)
    validation=dataset(a.n,810001,128,a.bs,device)
    config=vars(a)|{'hidden':128,'layers':2,'heads':8,'lr':3e-4,'validation_seed':810001,'test_seed':910001,'version':'bfs_scale_v1'}
    (out/'config.json').write_text(json.dumps(config,indent=2))
    start=time.time()
    for it in range(1,a.steps+1):
        m.train(); b=unpack(train.next(a.bs),device)
        optimizer.zero_grad(); loss=train_loss(m,b,a.corrupt)
        loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.); optimizer.step()
        if it==1 or it%100==0 or it==a.steps:
            val=evaluate(m,validation,fractions=(1.,))
            print(json.dumps({'step':it,'loss':float(loss.detach()),'seconds':time.time()-start,'val':val}),flush=True)
            tmp=out/'last.tmp'; torch.save({'model':m.state_dict(),'optimizer':optimizer.state_dict(),'step':it,'config':config},tmp); tmp.replace(out/'last.pt')
    results=[]
    for n in [a.n,32,64]:
        data=dataset(n,910001,512,8,device)
        for rate in [0.,.1,.3]:
            torch.manual_seed(920001)
            result={'n':n,'group':a.group,'seed':a.seed,**evaluate(m,data,rate)}
            results.append(result)
            (out/'evaluation.json').write_text(json.dumps(results,indent=2))
            print(json.dumps({'test':result}),flush=True)
    (out/'DONE').write_text('training and evaluation completed\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--group',choices=list('ABC'),default='A')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--n',type=int,default=16)
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--bs',type=int,default=16)
    p.add_argument('--corrupt',type=float,default=.05)
    p.add_argument('--out',default='runs/bfs_scale_smoke')
    p.add_argument('--smoke',action='store_true')
    main(p.parse_args())
