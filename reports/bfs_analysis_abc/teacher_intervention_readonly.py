import os
os.environ['CUDA_VISIBLE_DEVICES']='2';os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import sys,json,torch
ROOT=Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/new');sys.path[:0]=[str(ROOT/'experiments'),str(ROOT)]
from clrs_bfs_aligned import Model,batch
from clrs_bfs_v2 import teacher,candidates,discrete_noise
OUT=ROOT/'reports/bfs_analysis_abc/deep_v3'
torch.set_num_threads(2);torch.set_float32_matmul_precision('medium')
data=torch.load(ROOT/'runs/bfs_paper_aligned_data/test_n128.pt',weights_only=True)['data']
results=[]
with torch.no_grad():
 for g in 'AB':
  for seed in [42,1234,2025]:
   m=Model(g).cuda();ck=torch.load(ROOT/f'runs/bfs_paper_aligned_v1/{g}_seed{seed}/last.pt',map_location='cpu',weights_only=False);m.load_state_dict(ck['model']);m.eval()
   for inject in [1,2]:
    row=dict(group=g,seed=seed,inject=inject,graphs=64,eligible=0,clean=[0]*4,damaged=[0]*4)
    for start in range(0,64,16):
     b=batch(data,torch.arange(start,start+16),torch.device('cuda'));y,r=teacher(b,inject)
     clean=(torch.nn.functional.one_hot(y,128).float(),r,torch.zeros(16,128,m.hidden,device='cuda'))
     torch.manual_seed(920033+start+inject);mask=candidates(b,inject)&(torch.rand_like(r)<.5);damaged=discrete_noise(clean,mask)
     affected=(damaged[0].argmax(-1)!=y).any(-1)|(damaged[1]!=r).any(-1);row['eligible']+=int(affected.sum())
     for k in range(4):
      _,_,clean=m.step(b,clean);_,_,damaged=m.step(b,damaged);yy,rr=teacher(b,inject+k+1)
      for label,state in [('clean',clean),('damaged',damaged)]:
       good=(state[0].argmax(-1)==yy).all(-1)&((state[1]>.5)==(rr>.5)).all(-1)
       row[label][k]+=int((good&affected).sum())
    results.append(row)
(OUT/'teacher_discrete_interventions.json').write_text(json.dumps(results,indent=2));print('TEACHER_INTERVENTIONS_DONE')
