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

sys.path.insert(0,'PLAN-012')
from beyond_tasks.eq_eval import load
for tag,folder in [('Poly','poly-11'),('KG','kg-r8-d8'),('FSC','fsc-s16-f8-a100')]:
    for seed in (19,17,18):
        f=Path(f'PLAN-012/results-beyond-cd/{folder}/{seed}')
        ck=Path(f'tmp/runs/plan012-runs/c{seed}/{folder}/model.pt')
        receipt=read(f/'done.json')
        cf=f/'C/cases.jsonl.gz'
        assert sha(ck)==receipt['checkpoint_sha256']['C']
        assert sha(cf)==receipt['files']['C/cases.jsonl.gz']
        _,world,model=load(ck,'cpu')
        model.eval()
        assert model.mode=='mr'
        with gzip.open(cf,'rt') as stream:
            pool=[json.loads(line) for line in stream]
        peaks=[]
        def see(block,inputs,result):
            b,L,d=result.shape
            q,k,v=result.reshape(b,L,3,2,d//3//2).unbind(2)
            # EQ is last, so all keys are causal. This tap never edits the forward pass.
            prob=(torch.einsum('bhd,blhd->bhl',q[:,-1],k)/q.size(-1)**.5).softmax(-1)
            peaks.append(prob)
        hooks=[m.qkv.register_forward_hook(see) for m in model.blocks]
        for n in ([15,20,32] if tag=='KG' else [15,32]):
            rows=sorted([z for z in pool if z['split']=='test' and z['n']==n],key=lambda z:(z['batch'],z['i']))
            assert [(z['batch'],z['i']) for z in rows]==[divmod(i,32) for i in range(256)]
            X,Y,ref=[np.array([z[k] for z in rows]) for k in ('tokens','oracle','native')]
            H=[]; A=[]; logits=[]
            for batch in range(8):
                x=torch.tensor(X[32*batch:32*batch+32])
                peaks.clear()
                out,h=model(x,torch.full((32,),n),return_states=True)
                assert torch.equal(model.readout(h[-1,:,-1]).argmax(-1),out.argmax(-1))
                logits.append(model.readout(h[:,:,-1]).transpose(0,1).numpy())
                H.append(h.transpose(0,1).numpy())
                A.append(torch.stack(peaks).reshape(n,3,32,2,n+1).permute(2,0,1,3,4).numpy())
            pr=np.concatenate(logits)
            diff=pr.argmax(-1)!=ref[:,:n]
            meta=dict(task=tag,n=n,seed=seed,weight=sha(ck),cases=sha(cf),diff=int(diff.sum()),final_diff=int(diff[:,-1].sum()))
            assert diff.mean()<.02,meta
            save(f'{tag}-{seed}-{n}',meta,x=X,y=Y,reference=ref[:,:n],logits=pr,h=np.concatenate(H),attention=np.concatenate(A))
        for handle in hooks: handle.remove()
