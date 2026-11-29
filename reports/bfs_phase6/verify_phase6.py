"""Recalculate metrics and paired masks from full saved predictions."""
import csv,json,importlib.util
from pathlib import Path
import numpy as np
import torch
P=Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/new/reports/bfs_phase6');ROOT=P.parents[1]
spec=importlib.util.spec_from_file_location('p5',ROOT/'reports/bfs_phase5/evaluate_phase5.py');p5=importlib.util.module_from_spec(spec);spec.loader.exec_module(p5)
records=[]
for n in [32,64,128]:
 data=torch.load(ROOT/f'runs/bfs_paper_aligned_data/test_n{n}.pt',weights_only=True)['data'];a=data['adj'].numpy()>0;d=p5.distances(a,data['s'].numpy());gt=data['out'].numpy();truth=data['final_reach'].numpy()>.5
 for g in 'ABC':
  for seed in [42,1234,2025]:
   stem=f'{g}_{seed}_n{n}';rows=list(csv.DictReader((P/'raw_v2'/f'{stem}_trace.csv').open(encoding='utf-8-sig')));z=np.load(P/'raw_v2'/f'{stem}_predictions.npz');p=z['parent'];r=z['reach'];assert len(p)==len(rows)
   initial={}
   for start in range(0,len(rows),256):
    rr=rows[start:start+256];ids=np.array([int(x['graph_id']) for x in rr]);v=np.array([int(x['child']) for x in rr]);I=np.arange(len(rr));pp=p[start:start+len(rr)];reach=r[start:start+len(rr)]
    val=p5.validity(pp,a[ids],d[ids]);ok=reach==truth[ids];exact=(pp==gt[ids])&ok
    hit=d[ids]==0
    for _ in range(n):
     nxt=hit|hit[I[:,None],pp]
     if np.array_equal(hit,nxt):break
     hit=nxt
    chain=val&np.where(d[ids]>0,hit,True)
    for j,x in enumerate(rr):
     assert int(x['exact_fs'])==int(exact[j].all())
     assert int(x['semantic_fs'])==int((val[j]&ok[j]).all())
     assert int(x['child_parent_chain_valid'])==int(chain[j,v[j]])
     assert int(x['child_local_valid'])==int((val&ok)[j,v[j]])
     assert int(x['invalid_parent_count'])==int((~val[j]).sum())
     assert int(x['invalid_reach_count'])==int((~ok[j]).sum())
     assert int(x['invalid_parent_chain_count'])==int(((d[ids[j]]>0)&~chain[j]).sum())
     if int(x['step'])==0:initial[(int(x['graph_id']),x['condition'])]=(pp[j],reach[j],int(x['upstream']),int(x['child']))
   for gid in set(int(x['graph_id']) for x in rows):
    nat,nr,u,v=initial[(gid,'natural_clean')]
    for cond in ['paired_A','paired_B','paired_C','paired_D','paired_pending','natural_bad_child']:
     pp,rrr,_,_=initial[(gid,cond)];mask=np.ones(n,bool);mask[[u,v]]=False
     assert np.array_equal(pp[mask],nat[mask]) and np.array_equal(rrr[mask],nr[mask])
     if cond=='natural_bad_child':assert pp[v]==v and pp[u]==nat[u] and np.array_equal(rrr,nr)
     else:
      assert pp[u]==(u if cond in ['paired_B','paired_D'] else gt[gid,u])
      assert pp[v]==(v if cond in ['paired_C','paired_D','paired_pending'] else gt[gid,v])
      assert rrr[u] and rrr[v]==(cond!='paired_pending')
   records.append(dict(model=g,seed=seed,scale=n,rows=len(p),exact_semantic_chain_recalculated=True,paired_masks_verified=True));print('PASS',stem,flush=True)
(P/'VALIDATION.json').write_text(json.dumps(records,indent=2));print('ALL SAVED PREDICTIONS VERIFIED')
