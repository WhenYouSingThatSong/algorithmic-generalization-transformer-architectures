"""Phase-1 read-only diagnostics. Writes only to its own evidence directory."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['JAX_PLATFORMS']='cpu'
import sys
from pathlib import Path
ROOT=Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/new')
sys.path[:0]=[str(ROOT/'experiments'),str(ROOT)]
import collections
import hashlib
import json
import numpy as np
import torch
import torch.nn.functional as F
from clrs_bfs_aligned import Model,batch
from clrs_bfs_v2 import teacher

OUT=ROOT/'runs/bfs_alignment_audit_phase1'
OUT.mkdir(exist_ok=True)
torch.set_num_threads(2)


def distances(adj,source):
    adj=np.asarray(adj)>0
    seen=np.asarray(source)>.5
    dist=np.where(seen,0,-1)
    for d in range(1,adj.shape[-1]):
        new=np.any(adj & seen[:,:,None],axis=1)&~seen
        if not new.any(): break
        dist[new]=d; seen|=new
    return dist


def corpus(path):
    saved=torch.load(path,weights_only=True,map_location='cpu'); data=saved['data']
    n=data['s'].shape[-1]; total=len(data['s'])
    accum=collections.Counter(); hist=collections.Counter(); ds=[]
    for i in range(0,total,256):
        adj=data['adj'][i:i+256].numpy()>0; source=data['s'][i:i+256].numpy()
        d=distances(adj,source); ds.append(d)
        off=adj.copy(); off[:,np.arange(n),np.arange(n)]=False
        degrees=off.sum(-1); reach=d>=0; valid=d>0
        legal=off & (d[:,:,None]+1==d[:,None,:]) & reach[:,:,None] & valid[:,None,:]
        alternatives=legal.sum(1)
        parent=data['out'][i:i+256].numpy(); idx=np.arange(len(d))[:,None]; nodes=np.arange(n)[None,:]
        parent_ok=np.where(valid,legal[idx,parent,nodes],parent==nodes)
        length=data['lengths'][i:i+256].numpy()
        hist.update(d.max(-1).tolist())
        accum.update(dict(nodes=d.size,edges=int(off.sum()//2),degree_sum=int(degrees.sum()),
            isolated=int((degrees==0).sum()),reachable=int(reach.sum()),non_source=int(valid.sum()),
            multiparent=int(((alternatives>1)&valid).sum()),legal_parent_count=int(alternatives[valid].sum()),
            disconnected_graphs=int((~reach.all(-1)).sum()),directed_asymmetry=int((adj!=adj.transpose(0,2,1)).sum()),
            hint_distance_mismatch=int((length-1!=d.max(-1)).sum()),bad_parent=int((~parent_ok).sum()),
            bad_terminal=int((data['pi'][torch.as_tensor(length-1),torch.arange(i,min(i+256,total))].numpy()!=parent).sum()),
            distance_sum=int(d[reach].sum())))
    all_d=np.concatenate(ds)
    result=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),n=n,count=total,
        histogram=dict(sorted(hist.items())),mean_max_distance=float(all_d.max(-1).mean()),
        mean_degree=accum['degree_sum']/accum['nodes'],density=accum['degree_sum']/(accum['nodes']*(n-1)) if n>1 else 0,
        mean_edges=accum['edges']/total,reachable_fraction=accum['reachable']/accum['nodes'],
        mean_reachable_distance=accum['distance_sum']/accum['reachable'],
        multiparent_fraction=accum['multiparent']/max(1,accum['non_source']),
        mean_parent_choices=accum['legal_parent_count']/max(1,accum['non_source']),counts=dict(accum))
    return data,all_d,result


def metric(p,r,b,d):
    gt=b['out'].numpy(); reach=b['final_reach'].numpy()>.5
    p=p.numpy(); r=r.numpy()>.5
    adj=b['adj'].numpy()>0; n=gt.shape[-1]
    idx=np.arange(len(gt))[:,None]; nodes=np.arange(n)[None,:]
    valid=d>0; exact=p==gt
    legal=adj[idx,p,nodes] & (d[idx,p]+1==d) & (d[idx,p]>=0)
    legal=np.where(valid,legal,p==nodes)
    return dict(parent_exact=int((exact&valid).sum()),parent_legal=int((legal&valid).sum()),
        parent_count=int(valid.sum()),reach_correct=int((r==reach).sum()),nodes=gt.size,
        fully_exact=int((exact.all(-1)&(r==reach).all(-1)).sum()),
        fully_legal=int((legal.all(-1)&(r==reach).all(-1)).sum()),graphs=len(gt))


@torch.no_grad()
def diagnose(seed,corpora):
    ckpt=ROOT/f'runs/bfs_paper_aligned_v1/A_seed{seed}/last.pt'
    saved=torch.load(ckpt,map_location='cpu',weights_only=False)
    assert saved['epoch']==100
    m=Model('A');m.load_state_dict(saved['model']);m.eval()
    results=[]
    for n,(data,all_d) in corpora.items():
        # Fixed first 64 held-out examples: diagnostic only, not replacement test.
        totals={}; transitions={}
        for i in range(0,64,16):
            b=batch(data,torch.arange(i,i+16),torch.device('cpu'));d=all_d[i:i+16]
            depth=d.max(-1); state=m.initial(b)
            ever=np.zeros(16,dtype=bool); previous=None
            # Include per-sample d+K and shared step curves; max 13 steps here.
            for t in range(0,int(depth.max())+9):
                if t:
                    pl,rl,state=m.step(b,state)
                p=state[0].argmax(-1);r=state[1]
                good=(p==b['out']).all(-1).numpy() & ((r>.5)==(b['final_reach']>.5)).all(-1).numpy()
                if previous is not None:
                    transitions['correct_to_wrong']=transitions.get('correct_to_wrong',0)+int((previous&~good).sum())
                    transitions['correct_opportunities']=transitions.get('correct_opportunities',0)+int(previous.sum())
                ever|=good;previous=good
                for k in [0,1,2,4,8]:
                    select=depth+k==t
                    if select.any():
                        ids=torch.as_tensor(np.where(select)[0]);sub={key:(v[:,ids] if key in ('pi','reach') else v[ids]) for key,v in b.items()}
                        v=metric(p[ids],r[ids],sub,d[select]);key=f'd+{k}'
                        tot=totals.setdefault(key,collections.Counter());tot.update(v)
            transitions['ever_correct_graphs']=transitions.get('ever_correct_graphs',0)+int(ever.sum())
            # Teacher-forced evaluation of every valid adjacent transition.
            for t in range(1,int(b['lengths'].max())):
                valid=t<b['lengths']; y,r=teacher(b,t-1)
                st=(F.one_hot(y,n).float(),r,torch.zeros(len(y),n,m.hidden))
                pl,rl,_=m.step(b,st); yn,rn=teacher(b,t)
                mask=valid[:,None].expand_as(yn)
                tot=totals.setdefault('teacher_transitions',collections.Counter())
                tot.update(dict(parent_correct=int(((pl.argmax(-1)==yn)&mask).sum()),
                    reach_correct=int((((rl>0)==(rn>.5))&mask).sum()),nodes=int(mask.sum())))
                per=totals.setdefault(f'teacher_step_{t}',collections.Counter())
                per.update(dict(parent_correct=int(((pl.argmax(-1)==yn)&mask).sum()),
                    reach_correct=int((((rl>0)==(rn>.5))&mask).sum()),nodes=int(mask.sum()),
                    new_reach_total=int(((rn>r)&mask).sum()),
                    new_reach_correct=int(((rn>r)&mask&(rl>0)).sum())))
        results.append(dict(seed=seed,n=n,samples=64,metrics={k:dict(v) for k,v in totals.items()},transitions=transitions))
    return results


if __name__=='__main__':
    summaries=[];corpora={}
    for path in sorted((ROOT/'runs/bfs_paper_aligned_data').glob('*.pt')):
        data,d,report=corpus(path); summaries.append(report)
        if path.name.startswith('test_'): corpora[report['n']]=(data,d)
        print(json.dumps(report),flush=True)
    (OUT/'distribution.json').write_text(json.dumps(summaries,indent=2))
    diagnostics=[]
    for seed in [42,1234,2025]:
        diagnostics.extend(diagnose(seed,corpora))
        (OUT/'checkpoint_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
        print(json.dumps(dict(event='seed_diagnostics_complete',seed=seed)),flush=True)
    print('AUDIT_COMPLETE',flush=True)
