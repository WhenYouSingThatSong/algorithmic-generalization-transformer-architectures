import os
os.environ['CUDA_VISIBLE_DEVICES']='1';os.environ['JAX_PLATFORMS']='cpu'
import json,sys,collections
from pathlib import Path
import numpy as np,torch
ROOT=Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/new');sys.path[:0]=[str(ROOT/'experiments'),str(ROOT)]
from clrs_bfs_aligned import Model,batch
from clrs_bfs_v2 import teacher,candidates,discrete_noise,continuous_noise
OUT=ROOT/'reports/bfs_analysis_abc/deep_v3';OUT.mkdir(exist_ok=True)
torch.set_num_threads(2);torch.set_float32_matmul_precision('medium')
def dist(a,s):
 d=np.full(len(s),-1);d[np.argmax(s)]=0
 for k in range(len(s)):
  new=(a & (d>=0)[None,:]).any(1)&(d<0)
  if not new.any():break
  d[new]=k+1
 return d
def add(q,k,ok,mask):
 z=q.setdefault(k,[0,0]);z[0]+=int((ok&mask).sum());z[1]+=int(mask.sum())
def trans(q,old,new):
 for name,mask in [('WC',~old&new),('CW',old&~new),('WW',~old&~new),('CC',old&new)]:q[name]=q.get(name,0)+int(mask.sum())
@torch.no_grad()
def run(g,s):
 data=torch.load(ROOT/'runs/bfs_paper_aligned_data/test_n128.pt',weights_only=True)['data']
 ck=torch.load(ROOT/f'runs/bfs_paper_aligned_v1/{g}_seed{s}/last.pt',map_location='cpu',weights_only=False)
 assert ck['epoch']==100
 m=Model(g);m.load_state_dict(ck['model']);m.eval();m.to('cuda')
 original_step=m.step
 def step_gpu(b,state):
  bb={k:v.to('cuda') for k,v in b.items()};ss=tuple(v.to('cuda') for v in state)
  pl,rl,ns=original_step(bb,ss)
  return pl.cpu(),rl.cpu(),tuple(v.cpu() for v in ns)
 m.step=step_gpu
 report=dict(group=g,seed=s,epoch=100,checkpoint_files=[p.name for p in (ROOT/f'runs/bfs_paper_aligned_v1/{g}_seed{s}').glob('*.pt')],parent={},curves={},recovery={})
 records=[];ps=[];rs=[]
 for start in range(0,1024,16):
  b=batch(data,torch.arange(start,start+16),torch.device('cpu'));ds=np.stack([dist(a.numpy()>0,x.numpy()) for a,x in zip(b['adj'],b['s'])]);d=torch.tensor(ds)
  st=m.initial(b);prev=None;bp=[];br=[]
  deg=(b['adj'].sum(-1)-1)[torch.arange(16),b['s'].argmax(-1)].numpy()
  for t in range(13):
   if t:pl,rl,st=m.step(b,st)
   p=st[0].argmax(-1);r=st[1]>.5; y,yr=teacher(b,t)
   eq=p==y;re=r==(yr>.5);joint=eq&re
   finaleq=p==b['out'];finalre=r==(b['final_reach']>.5)
   q=report['curves'].setdefault(str(t),{})
   add(q,'parent',eq,torch.ones_like(eq));add(q,'reach',re,torch.ones_like(re));add(q,'joint',joint,torch.ones_like(joint));add(q,'terminal_FS',finaleq.all(-1)&finalre.all(-1),torch.ones(16,dtype=torch.bool))
   if prev is not None:trans(q.setdefault('node_transition',{}),prev,joint)
   prev=joint;bp.append(p.numpy());br.append(r.numpy())
   if t==4:
    q=report['parent'];add(q,'source',finaleq,d==0);add(q,'non_source',finaleq,d>0);add(q,'unreachable',finaleq,d<0)
    for depth in range(4):add(q,f'depth_{depth}',finaleq,d==depth)
    parentdist=d.gather(1,p);edge=b['adj'].gather(1,p[:,:,None]).squeeze(-1) if False else b['adj'][torch.arange(16)[:,None],p,torch.arange(128)[None,:]]
    for j in range(16):
     wrong=~finaleq[j];eligible=wrong&(d[j]>0)
     records.append(dict(id=start+j,degree=int(deg[j]),dmax=int(d[j].max()),parent_errors=int(wrong.sum()),reach_errors=int((~finalre[j]).sum()),self_errors=int((eligible&(p[j]==torch.arange(128))).sum()),nonedge_errors=int((eligible&(edge[j]==0)).sum()),legal_alternative_errors=int((eligible&(edge[j]>0)&(parentdist[j]==d[j]-1)&(parentdist[j]>=0)).sum())))
  ps.append(np.stack(bp));rs.append(np.stack(br))
  if start<64:
   # Natural model states, same field/noise operators as training. Gate forced
   # on for intervention; candidate nodes and 0.5 selection match training.
   for inject in [1,2]:
    for strength in ([.1,.5] if g=='C' else [.1,.5]):
     torch.manual_seed(920023+start+inject)
     clean=m.initial(b)
     for _ in range(inject):_,_,clean=m.step(b,clean)
     mask=candidates(b,inject)&(torch.rand_like(b['s'])<strength)
     damaged=continuous_noise(clean,mask,.1) if g=='C' else discrete_noise(clean,mask)
     changed=(damaged[2]!=clean[2]).any(-1) if g=='C' else ((damaged[0].argmax(-1)!=clean[0].argmax(-1))|(damaged[1]!=clean[1]))
     y,yr=teacher(b,inject);prior=(clean[0].argmax(-1)==y).all(-1)&((clean[1]>.5)==(yr>.5)).all(-1)
     elig=prior&changed.any(-1);q=report['recovery'].setdefault(f't{inject}_candidate_rate{strength}',dict(eligible=0,changed_nodes=0,clean=[],damaged=[],clean_all=[],damaged_all=[],total=0,prior_correct=0,prior_wrong=0,damaged_from_wrong=[],clean_from_wrong=[]))
     q['eligible']+=int(elig.sum());q['changed_nodes']+=int(changed.sum());q['total']+=len(prior);q['prior_correct']+=int(prior.sum());q['prior_wrong']+=int((~prior).sum())
     for k in range(1,5):
      _,_,clean=m.step(b,clean);_,_,damaged=m.step(b,damaged);y,yr=teacher(b,inject+k)
      for label,st2 in [('clean',clean),('damaged',damaged)]:
       if len(q[label])<k:q[label].append(0)
       good=(st2[0].argmax(-1)==y).all(-1)&((st2[1]>.5)==(yr>.5)).all(-1)
       q[label][k-1]+=int((good&elig).sum())
       if len(q[label+'_all'])<k:q[label+'_all'].append(0);q[label+'_from_wrong'].append(0)
       q[label+'_all'][k-1]+=int(good.sum());q[label+'_from_wrong'][k-1]+=int((good&~prior).sum())
 report['graphs']=records
 baseline=json.loads((ROOT/f'runs/bfs_paper_aligned_v1/{g}_seed{s}/evaluation.json').read_text());base=next(x['depth_budget'] for x in baseline if x['n']==128)
 report['regression']={'expected':base,'recomputed_parent':1-sum(x['parent_errors'] for x in records)/(1024*128),'recomputed_reach':1-sum(x['reach_errors'] for x in records)/(1024*128),'recomputed_FS':sum(x['parent_errors']==0 and x['reach_errors']==0 for x in records)/1024}
 np.savez_compressed(OUT/f'{g}_{s}_trajectories.npz',parent=np.concatenate(ps,axis=1),reach=np.concatenate(rs,axis=1))
 (OUT/f'{g}_{s}.json').write_text(json.dumps(report,indent=2));print('DONE',g,s,flush=True)
for g in 'ABC':
 for s in [42,1234,2025]:
  if not (OUT/f'{g}_{s}.json').exists():run(g,s)
