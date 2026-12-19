"""Run from repository root. New output directory per run; no parameter updates."""
import sys, os, json, gzip, hashlib, time
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(5)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
root=Path(sys.argv[1])
root.mkdir(exist_ok=True)
def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f):
    return json.loads(Path(f).read_text())
def save(name,meta,**kw):
    for k,a in kw.items():
        assert np.isfinite(a).all(),k
    p=root/(name+'.npz')
    with p.open('xb') as out:
        np.savez(out,**kw)
    meta.update(sha256=sha(p),script=sha(__file__),torch=str(torch.__version__),device="cpu")
    with p.with_suffix('.json').open('x') as f:
        json.dump(meta,f,indent=2)
    print(name,meta.get('diff'),round(time.monotonic()-start,2),flush=True)
start=time.monotonic()

sys.path.insert(0,'PLAN-014')
from types import SimpleNamespace
from frozen_long import get_model,graphs
from frozen_long_trace import collate,decisions
args=SimpleNamespace(data=Path('tmp'))
old=Path('tmp/plan014-frozen-h100-v1')
spec=read(old/'spec.json')
pool={s:graphs(args,s)[64:96] for s in ('sparse','depth20')}
for seed in map(int,sys.argv[2:]):
    model=get_model(args,'C',seed,'cpu').eval()
    ck=sha(args.data/f'plan014-wide-full/C-cls/seed-{seed}/last.pt')
    assert ck==spec['pins'][f'C-{seed}']['weight']
    tap=[]
    handle=model.hidden_gate.register_forward_hook(lambda mod,inputs,z:tap.append(inputs[0]))
    for split,examples in pool.items():
        folder=old/f'cases/C-{seed}-{split}'
        f=folder/'FR.npz'
        assert sha(f)==read(folder/'done.json')['files']['FR.npz']
        batch=collate(examples)
        x=batch.inputs
        layout=model._layout(x)
        state=model.initial_state(x)
        records=[]
        for t in range(max(e.depth for e in examples)+100):
            out=model._step(x,state,layout)
            state=out.state
            records.append((decisions(out),state[2],out.distance_logits,out.reach_logit,out.pred_prob))
        assert len(tap)==len(records)
        data=dict(zip(('pred','h','logits','reach','parent_prob'),(torch.stack(z).numpy() for z in zip(*records))))
        data['node']=torch.stack(tap).numpy()
        tap.clear()
        N=0;diff=0;pdiff=0
        drift=np.zeros((101,3),dtype=int)
        early=[];repeat=0
        chk=model.initial_state(x)
        for r in range(len(records)):
            second=model._step(x,chk,layout)
            chk=second.state
            assert torch.equal(decisions(second),records[r][0])
            assert torch.equal(chk[2],records[r][1])
        assert len(tap)==len(records)
        tap.clear()
        with np.load(f) as archive:
            for i,e in enumerate(examples):
                a=archive[str(e.seed)]
                d=data['pred'][:e.depth+100,i,:len(e.neighbors)]!=a
                N+=len(a)*len(e.neighbors)
                diff+=int(d[:,:,:2].any(-1).sum())
                pdiff+=int(d[:,:,2].sum())
                u=np.arange(a.shape[1])!=e.source
                old_out=np.where(a[:,u,1]>0,a[:,u,0].astype(int),-1)
                ptr=data['pred'][:len(a),i,:a.shape[1]][:,u]
                new_out=np.where(ptr[:,:,1]>0,ptr[:,:,0].astype(int),-1)
                bad=(new_out!=old_out)
                early.append([bad[:e.depth].sum(),bad[:e.depth].size])
                drift[:,0]+=bad[e.depth-1:].sum(1)
                drift[:,1]+=u.sum()
                drift[:,2]+=bad[e.depth-1:].any(1)

        meta=dict(seed=seed,task='BF',split=split,weight=ck,payload=spec['payloads'][split],archive=sha(f),
                  n_eval=N,diff=diff,parent_diff=pdiff)
        meta.update(through_H=np.sum(early,axis=0).tolist(), drift=drift.tolist(), exact_cpu_repeat=True)
        print(split,meta['through_H'],drift[[0,10,100],0],flush=True)
        save(f'BF-{seed}-{split}',meta,**{k:v for k,v in data.items() if k in ('pred','h','logits','reach')},src=x.source.numpy(),valid=x.valid.numpy(),target=batch.distance.numpy(),reached=batch.reached.numpy(),
             graph=np.array([e.seed for e in examples]),depth=np.array([e.depth for e in examples]),
             neighbors=x.neighbors.numpy(),weights=x.weights.numpy())
    handle.remove()
