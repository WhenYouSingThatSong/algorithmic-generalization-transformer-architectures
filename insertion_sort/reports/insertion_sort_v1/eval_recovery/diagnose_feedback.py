"""Separate n32 diagnostic; never replaces primary free-running results."""
import os
os.environ['JAX_PLATFORMS']='cpu'
import sys,json,hashlib
from pathlib import Path
import torch,numpy as np
ROOT=Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/new');TASK=ROOT/'insertion_sort'
sys.path[:0]=[str(TASK),str(ROOT),str(TASK/'reports/insertion_sort_v1/eval_recovery')]
from train_insertion import Model,dataset,teacher,teacher_state,loss_fn
from evaluate_existing import fixed_encode,order_from_predecessor

@torch.inference_mode()
def main():
 torch.set_num_threads(2);torch.manual_seed(42)
 out=TASK/'reports/insertion_sort_v1/eval_recovery';ck=TASK/'runs/insertion_sort_v1/A_seed42/last.pt';digest=hashlib.sha256(ck.read_bytes()).hexdigest()
 x=torch.load(ck,map_location='cpu',weights_only=False);m=Model('A',256,2,16);m.load_state_dict(x['model'],strict=True);m.to('cuda:1').eval().requires_grad_(False)
 data=dataset(32,910003,1024,16,torch.device('cuda:1'));result={}
 for protocol in ['teacher_transitions','clrs_initial_original_hidden','clrs_initial_zero_hidden']:
  correct=total=exact=valid=ic=jc=controls=0;loss=0.;loops=0
  for b in data:
   st=teacher_state(b,0,m)
   for t in range(1,32):
    if protocol=='teacher_transitions':st=teacher_state(b,t-1,m)
    elif protocol=='clrs_initial_zero_hidden':st=(*st[:3],torch.zeros_like(st[3]))
    pl,il,jl,nxt=m.step(b,st);y,yi,yj=teacher(b,t)
    st=fixed_encode(m,pl,il,jl,nxt[3],32)
    if protocol=='teacher_transitions' or t==31:
     eq=pl.argmax(-1)==y;correct+=int(eq.sum());total+=eq.numel();exact+=int(eq.all(-1).sum())
     ic+=int((st[1].argmax(-1)==yi.argmax(-1)).sum());jc+=int((st[2].argmax(-1)==yj.argmax(-1)).sum());controls+=len(y)
     _,v=order_from_predecessor(pl.argmax(-1).cpu().numpy());valid+=int(v.sum())
     loss+=float(loss_fn(pl,il,jl,y,yi,yj));loops+=1
  result[protocol]=dict(pointer_accuracy=correct/total,pointer_exact=exact/controls,valid_chain_rate=valid/controls,i_accuracy=ic/controls,j_accuracy=jc/controls,loss_raw128_control_ce=loss/loops,comparison_states=controls)
  print(protocol,result[protocol],flush=True)
 assert hashlib.sha256(ck.read_bytes()).hexdigest()==digest
 (out/'feedback_diagnostic.json').write_text(json.dumps(result,indent=2))
 # Reference decoder tests, including stable duplicates and malformed chains.
 from clrs._src.algorithms.sorting import insertion_sort
 from clrs._src import probing,specs
 for values in [[1.],[2.,2.,1.,2.],[4.,3.,2.,1.],[1.,2.,3.]]:
  _,probes=insertion_sort(np.array(values));h=probes['hint']['node']['pred_h']['data']
  o,v=order_from_predecessor(h.astype(int));assert v.all()
  for t,order in enumerate(o):assert order.tolist()==sorted(range(t+1),key=lambda k:values[k])+list(range(t+1,len(values)))
 assert not order_from_predecessor(np.array([[0,1],[1,0]]))[1].any()
 print('DECODER_TESTS_PASS',flush=True)
if __name__=='__main__':main()
