"""Paper-config-aligned BFS transfer, with immutable fixed datasets and epochs."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
import yaml
from clrs_bfs_phase2_v2 import Model as V2, train_loss, evaluate, recovery
from clrs_bfs_scale import unpack, clrs
from Simtransformer.simtransformer.model_base import TransformerEncoder
from Simtransformer.simtransformer.utils import EasyDict

ROOT=Path(__file__).resolve().parents[1]


class Model(V2):
    def __init__(self,group):
        source=ROOT/'experiments/configs'/('strict_unlocking_B' if group in ('B','AL') else 'strict_unlocking_A')/'model_config.yaml'
        config=yaml.safe_load(source.read_text())
        config['causal_attn']=False  # BFS graph nodes do not have a causal token order.
        super().__init__(group,config['hidden_size'])
        self.enc=TransformerEncoder(EasyDict(config))
        self.architecture=config


def fixed_data(n,count,seed,path):
    path=Path(path)
    if path.exists():
        saved=torch.load(path,map_location='cpu',weights_only=True)
        assert saved['meta']==dict(n=n,count=count,seed=seed)
        return saved['data']
    print(json.dumps(dict(event='generating_fixed_dataset',n=n,count=count,seed=seed)),flush=True)
    sampler,_=clrs.build_sampler('bfs',seed=seed,num_samples=count,length=n)
    # next(batch_size) samples WITH REPLACEMENT. next() retrieves every generated
    # graph exactly once, which is essential for fixed epochs and unique test IDs.
    data=unpack(sampler.next(),torch.device('cpu'))
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    torch.save(dict(meta=dict(n=n,count=count,seed=seed),data=data),tmp)
    tmp.replace(path)
    return data


def batch(data,indices,device):
    result={k:(v[:,indices] if k in ('pi','reach') else v[indices]).to(device)
            for k,v in data.items()}
    h=int(result['lengths'].max())
    result['pi']=result['pi'][:h]; result['reach']=result['reach'][:h]
    return result


def batches(data,device,bs=32):
    return [batch(data,torch.arange(i,min(i+bs,len(data['s']))),device)
            for i in range(0,len(data['s']),bs)]


@torch.no_grad()
def validate(m,data,device):
    # Only the preregistered depth budget during training; full curves at end.
    from clrs_bfs_v2 import counts,row
    m.eval(); totals=[0]*6
    loops=max(1,int(data['lengths'].max())-1)+1
    for b in batches(data,device):
        state=m.initial(b)
        for _ in range(loops): pl,rl,state=m.step(b,state)
        totals=[x+y for x,y in zip(totals,counts(pl,rl,b))]
    return dict(loops=loops,uses_oracle_depth=True,**row(totals))


def smoke(group, seed, device):
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(2)
    sampler, _ = clrs.build_sampler('bfs', seed=seed, num_samples=4, length=8)
    b = unpack(sampler.next(2), device)
    m = Model(group).to(device); m.train()
    loss = train_loss(m, b, .05, .5, .1)
    assert torch.isfinite(loss), f'nonfinite smoke loss: {loss}'
    loss.backward()
    grad = sum(float(x.grad.abs().sum()) for x in m.parameters() if x.grad is not None)
    assert grad > 0, 'no gradient in smoke test'
    print(json.dumps(dict(event='phase2_smoke_pass', group=group, seed=seed,
                          loss=float(loss.detach()), grad=grad)), flush=True)


def main(a):
    torch.set_num_threads(2); torch.set_float32_matmul_precision('medium')
    if a.smoke:
        smoke(a.group, a.seed, torch.device(a.device)); return
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device=torch.device(a.device)
    if device.type=='cuda': torch.cuda.set_per_process_memory_fraction(.22)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    cache=ROOT/'runs/bfs_paper_aligned_data'
    tr=fixed_data(32,50000,710003,cache/'train_n32.pt')
    va=fixed_data(128,1000,810003,cache/'val_n128.pt')
    m=Model(a.group).to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=.01)
    config=dict(version='bfs_phase2_v1',group=a.group,seed=a.seed,n=32,
        train_count=50000,batch_size=32,epochs=100,updates=156300,
        train_data_seed=710003,validation_seed=810003,test_seed=910003,
        validation_n=128,validation_count=1000,test_sizes=[32,64,128],test_count=1024,
        architecture=m.architecture,optimizer=dict(name='AdamW',lr=.001,betas=[.9,.999],eps=1e-8,weight_decay=.01),
        scheduler=None,gradient_clip=None,precision='float32',matmul_precision='medium',
        compile=False,batch_corruption_prob=.05,token_corruption_prob=.5,continuous_sigma=.1,
        terminal_extension=0,device=str(device),selection='last epoch',
        scope='BFS transfer, not original DAG reproduction',
        exceptions=['bidirectional graph attention','BFS encoder and pointer/reach heads',
                    'C uses A architecture and hidden-noise extension','eager execution instead of compile'],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), phase2_parent='clrs_bfs_aligned.py',
        train_sha256=hashlib.sha256((cache/'train_n32.pt').read_bytes()).hexdigest())
    first_epoch=0; global_step=0; elapsed=0.
    rng=torch.Generator().manual_seed(a.seed)
    if (out/'last.pt').exists():
        saved=torch.load(out/'last.pt',map_location=device,weights_only=False)
        assert saved['config']==config,'Resume configuration changed'
        m.load_state_dict(saved['model']); opt.load_state_dict(saved['optimizer'])
        first_epoch=saved['epoch']; global_step=saved['global_step']; elapsed=saved['seconds']
        torch.set_rng_state(saved['torch_rng'].cpu()); rng.set_state(saved['shuffle_rng'].cpu())
        if device.type=='cuda': torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']])
    elif (out/'config.json').exists():
        assert json.loads((out/'config.json').read_text())==config
    (out/'config.json').write_text(json.dumps(config,indent=2))
    start=time.time()
    for epoch in range(first_epoch,100):
        indices=torch.randperm(50000,generator=rng)
        m.train(); loss_sum=0.; seen=0
        for i in range(0,50000,32):
            b=batch(tr,indices[i:i+32],device)
            opt.zero_grad(); loss=train_loss(m,b,.05,.5,.1)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            loss.backward(); opt.step()
            global_step+=1; loss_sum+=float(loss.detach())*len(b['s']); seen+=len(b['s'])
            if global_step==1 or global_step%100==0:
                print(json.dumps(dict(event='progress',epoch=epoch+1,global_step=global_step,
                    loss=float(loss.detach()),seconds=elapsed+time.time()-start)),flush=True)
        val=validate(m,va,device)
        seconds=elapsed+time.time()-start
        print(json.dumps(dict(event='epoch_complete',epoch=epoch+1,global_step=global_step,
                             train_loss=loss_sum/seen,val=val,seconds=seconds)),flush=True)
        ckpt=dict(model=m.state_dict(),optimizer=opt.state_dict(),config=config,
            epoch=epoch+1,global_step=global_step,seconds=seconds,torch_rng=torch.get_rng_state(),
            shuffle_rng=rng.get_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [])
        torch.save(ckpt,out/'last.tmp'); (out/'last.tmp').replace(out/'last.pt')
    results=[]
    for n in [32,64,128]:
        data=fixed_data(n,1024,910003,cache/f'test_n{n}.pt')
        bs=batches(data,device,16)
        torch.manual_seed(920003)
        result=dict(n=n,group=a.group,seed=a.seed,**evaluate(m,bs),recovery=recovery(m,bs))
        results.append(result)
        (out/'evaluation.json').write_text(json.dumps(results,indent=2))
    (out/'DONE').write_text('100 epochs and evaluation complete\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--group',choices=['A','B','AL','C','D'],required=True)
    p.add_argument('--seed',type=int,required=True); p.add_argument('--device',default='cuda')
    p.add_argument('--out',required=True); p.add_argument('--smoke',action='store_true'); main(p.parse_args())



