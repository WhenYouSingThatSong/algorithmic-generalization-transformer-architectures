"""Evaluation-only recovery. Run from a NEW output directory; no training imports execute main."""
import os
os.environ['JAX_PLATFORMS']='cpu'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE']='false'
import argparse, csv, hashlib, json, sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/new')
sys.path[:0]=[str(ROOT/'experiments'),str(ROOT)]
from train_insertion import Model, dataset, teacher

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def statehash(m):
    h=hashlib.sha256()
    for k,v in m.state_dict().items():h.update(k.encode());h.update(v.cpu().numpy().tobytes())
    return h.hexdigest()

def order_from_predecessor(p):
    """Reject malformed chains, never repair with sorting or a matching solver."""
    p=np.asarray(p); B,n=p.shape; idx=np.arange(n)[None,:]
    valid=((p>=0)&(p<n)).all(1); roots=p==idx
    valid &= roots.sum(1)==1
    counts=np.zeros((B,n),int); successor=np.full((B,n),-1,int)
    for v in range(n):
        selected=(p[:,v]!=v)&(p[:,v]>=0)&(p[:,v]<n); b=np.flatnonzero(selected)
        counts[b,p[b,v]]+=1;successor[b,p[b,v]]=v
    valid &= (counts<=1).all(1)
    cur=roots.argmax(1);order=np.full((B,n),-1,int);visited=np.zeros((B,n),bool)
    for t in range(n):
        ok=(cur>=0)&(cur<n);b=np.flatnonzero(ok)
        valid[b] &= ~visited[b,cur[b]]
        visited[b,cur[b]]=True;order[b,t]=cur[b]
        nxt=np.full(B,-1,int);nxt[b]=successor[b,cur[b]];cur=nxt
    valid &= visited.all(1)
    return order,valid

def fixed_encode(m,pl,il,jl,z,n):
    assert pl.shape[-2:]==(n,n) and il.shape[-1]==jl.shape[-1]==128
    # Heads keep all 128 learned parameters. Only real positions are legal
    # inference candidates, like pl[..., :n] in the original pointer head.
    return m.encode(pl,il[:,:n],jl[:,:n],z)

def ratios(c):
    out=dict(c)
    for name,num,den in [('pointer_accuracy','pointer_correct','nodes'),('element_accuracy','element_correct','nodes'),
      ('exact_sequence_accuracy','sequence_exact','graphs'),('sorting_success_rate','sorted','graphs'),
      ('valid_chain_rate','valid','graphs'),('intermediate_pointer_accuracy','hint_correct','nodes'),
      ('i_accuracy','i_correct','graphs'),('j_accuracy','j_correct','graphs')]:
        out[name]=c[num]/c[den] if c[den] else None
    for name,num,den in [('error_recovery_rate','WC','previous_wrong'),('error_propagation_rate','CW','previous_correct'),
                         ('state_stability','unchanged','graphs'),('oscillation_rate','oscillating','graphs')]:
        out[name]=c.get(num,0)/c[den] if c.get(den,0) else None
    return out

@torch.inference_mode()
def rollout(m,b,horizon):
    state=m.initial(b);n=b['key'].shape[1];p=[];im=[];jm=[];raw_invalid=0
    for t in range(horizon+1):
        if t:
            # No padding/truncation of an already-invalid state is permitted.
            assert state[0].shape[1:]==(n,n) and state[1].shape[1:]==state[2].shape[1:]==(n,)
            pl,il,jl,nxt=m.step(b,state)
            raw_invalid+=int((il.argmax(-1)>=n).sum()+(jl.argmax(-1)>=n).sum())
            state=fixed_encode(m,pl,il,jl,nxt[3],n)
        p.append(state[0].argmax(-1).cpu().numpy());im.append(state[1].argmax(-1).cpu().numpy());jm.append(state[2].argmax(-1).cpu().numpy())
    return np.stack(p),np.stack(im),np.stack(jm),raw_invalid

def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    assert not (out/'evaluation_summary.json').exists(),'Do not overwrite an existing evaluation'
    torch.manual_seed(42);np.random.seed(42);torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ckpath=ROOT/'runs/insertion_sort_v1/A_seed42/last.pt';before=sha(ckpath)
    saved=torch.load(ckpath,map_location='cpu',weights_only=False)
    assert saved['group']=='A' and saved['seed']==42
    model=Model('A',256,2,16);model.load_state_dict(saved['model'],strict=True)
    # Every model tensor must equal the loaded checkpoint, including unused heads.
    assert all(torch.equal(v,saved['model'][k]) for k,v in model.state_dict().items())
    model.to(a.device).eval();model.requires_grad_(False);initial_hash=statehash(model)
    def forbidden(*args,**kwargs):raise AssertionError('Optimizer step forbidden during evaluation')
    torch.optim.AdamW.step=forbidden
    manifest={'checkpoint_sha256_before':before,'checkpoint_keys':list(saved),'metadata':{k:v for k,v in saved.items() if k!='model'},
      'architecture':{'hidden':256,'layers':2,'heads':16,'position':'NoPE','source':'queue command and strict state_dict'},
      'protocol':'original initial identity parent + original hidden feedback; only control-head valid-domain decoding repaired',
      'epoch_metadata':'not saved; source saves only after its 100-epoch loop; log ends at epoch91 by 10-epoch logging',
      'source_hashes':{str(p):sha(p) for p in [ROOT/'experiments/train_insertion.py',ROOT/'experiments/clrs_bfs_recursive_train.py',Path(__file__)]},
      'device':a.device,'test_seed':910003,'test_count':1024,'batch':16,'sizes':[]}
    # Reconstruct the exact candidate training input population WITHOUT training
    # or building labels: SortingSampler uses this RNG and uniform draw only.
    train_rng=np.random.RandomState(710045)
    train_inputs=train_rng.uniform(size=(50000,32)).astype(np.float32)
    train_keys={x.tobytes() for x in train_inputs}
    curves=[];samples=[]
    for n in [32,64,128]:
        print('DATA',n,flush=True)
        data=dataset(n,910003,1024,16,torch.device(a.device))
        keys=np.concatenate([b['key'].cpu().numpy() for b in data]);truth=np.concatenate([b['out'].cpu().numpy() for b in data])
        # Verify reconstruction agrees with exact same official RNG sampling.
        check=dataset(32,710045,4,4,torch.device('cpu'))[0]['key'].numpy()
        assert all(x.tobytes() in train_keys for x in check)
        overlap=sum(x.tobytes() in train_keys for x in keys) if n==32 else 0
        assert overlap==0
        assert all((b['lengths']==n).all() for b in data)
        for b in data:assert torch.equal(b['pred'][n-1],b['out'])
        # Small-batch reproduction of the original defect and repaired forward.
        b=data[0];st=model.initial(b)
        with torch.inference_mode():
            pl,il,jl,nxt=model.step(b,st);bad=model.encode(pl,il,jl,nxt[3])
            if n<128:
                try:model.step(b,bad)
                except RuntimeError as e:assert 'stack expects' in str(e)
                else:raise AssertionError('Expected original shape defect')
            good=fixed_encode(model,pl,il,jl,nxt[3],n);model.step(b,good)
        first=rollout(model,b,n-1+8);repeat=rollout(model,b,n-1+8)
        assert all(np.array_equal(x,y) for x,y in zip(first[:3],repeat[:3]))
        print('SMOKE_AND_REPEAT_PASS',n,flush=True)
        totals=[{} for _ in range(n+8)];allp=[];alli=[];allj=[];invalid=0
        for bi,b in enumerate(data):
            p,ip,jp,count=first if bi==0 else rollout(model,b,n-1+8)
            invalid+=count;allp.append(p);alli.append(ip);allj.append(jp)
            gt=b['out'].cpu().numpy();key=b['key'].cpu().numpy();target=np.argsort(key,axis=1,kind='stable');target_values=np.take_along_axis(key,target,axis=1)
            for t in range(n+8):
                order,valid=order_from_predecessor(p[t]);values=np.take_along_axis(key,np.maximum(order,0),axis=1)
                eq=p[t]==gt;hint=b['pred'][min(t,n-1)].cpu().numpy();oldeq=p[t-1]==gt if t else None
                fields=dict(graphs=len(key),nodes=key.size,pointer_correct=int(eq.sum()),element_correct=int(((values==target_values)&valid[:,None]).sum()),
                  sequence_exact=int(((order==target).all(1)&valid).sum()),sorted=int(((np.diff(values,axis=1)>=0).all(1)&valid).sum()),valid=int(valid.sum()),hint_correct=int((p[t]==hint).sum()),
                  i_correct=int((ip[t]==b['i'][min(t,n-1)].argmax(-1).cpu().numpy()).sum()),j_correct=int((jp[t]==b['j'][min(t,n-1)].argmax(-1).cpu().numpy()).sum()))
                if t:
                    fields.update(WC=int((~oldeq&eq).sum()),CW=int((oldeq&~eq).sum()),WW=int((~oldeq&~eq).sum()),previous_wrong=int((~oldeq).sum()),previous_correct=int(oldeq.sum()),
                      unchanged=int(((p[t]==p[t-1]).all(1)&(ip[t]==ip[t-1])&(jp[t]==jp[t-1])).sum()),
                      stable_wrong=int(((p[t]==p[t-1]).all(1)&~eq.all(1)).sum()),
                      oscillating=int(((p[t]==p[t-2]).all(1)&~(p[t]==p[t-1]).all(1)).sum()) if t>=2 else 0)
                for k,v in fields.items():totals[t][k]=totals[t].get(k,0)+v
            if bi%16==0:print('BATCH',n,bi,flush=True)
        allp=np.concatenate(allp,axis=1);alli=np.concatenate(alli,axis=1);allj=np.concatenate(allj,axis=1)
        path=out/f'trajectories_n{n}.npz';np.savez_compressed(path,parent=allp,i=alli,j=allj,key=keys,truth=truth)
        rows=[dict(n=n,loop=t,**ratios(c)) for t,c in enumerate(totals)];curves+=rows
        manifest['sizes'].append(dict(n=n,unique_test_inputs=len({x.tobytes() for x in keys}),train_overlap=overlap,repeat_identical=True,raw_invalid_control_argmax_count=invalid,
          primary=rows[n-1],extra_8=rows[-1],trajectory_sha256=sha(path)))
        for ix in range(3):samples.append(dict(n=n,id=ix,input=keys[ix].tolist(),target_parent=truth[ix].tolist(),predicted_parent_by_loop=allp[:,ix].tolist(),i_by_loop=alli[:,ix].tolist(),j_by_loop=allj[:,ix].tolist()))
        print('RESULT',json.dumps(manifest['sizes'][-1]),flush=True)
    for name,fields in [('loop_accuracy.csv',None),('error_recovery.csv',['n','loop','WC','CW','WW','previous_wrong','previous_correct','error_recovery_rate','error_propagation_rate','state_stability','stable_wrong','oscillation_rate'])]:
        names=fields or sorted({k for row in curves for k in row})
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=names,extrasaction='ignore');w.writeheader();w.writerows(curves)
    manifest.update(checkpoint_sha256_after=sha(ckpath),state_dict_unchanged=statehash(model)==initial_hash,all_grads_none=all(p.grad is None for p in model.parameters()),optimizer_steps=0,training_performed=False)
    assert manifest['checkpoint_sha256_after']==before and manifest['state_dict_unchanged'] and manifest['all_grads_none']
    (out/'evaluation_summary.json').write_text(json.dumps(manifest,indent=2))
    (out/'sample_predictions.json').write_text(json.dumps(samples))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(15,4))
    for ax,n in zip(axs,[32,64,128]):
        rows=[r for r in curves if r['n']==n]
        for k in ['pointer_accuracy','element_accuracy','exact_sequence_accuracy','intermediate_pointer_accuracy']:ax.plot([r['loop'] for r in rows],[r[k] for r in rows],label=k)
        ax.axvline(n-1,color='gray',linestyle='--');ax.set_title(f'n={n}');ax.set_xlabel('Loop');ax.set_ylim(0,1);ax.legend(fontsize=6)
    fig.tight_layout();fig.savefig(out/'accuracy_vs_loop.png',dpi=160)
    print('EVALUATION_COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--device',default='cpu');main(p.parse_args())
