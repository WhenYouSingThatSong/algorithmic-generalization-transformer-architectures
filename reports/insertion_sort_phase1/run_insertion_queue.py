import os,subprocess,time,json
from pathlib import Path
ROOT=Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/new');RUN=ROOT/'runs/insertion_sort_v1';RUN.mkdir(parents=True,exist_ok=True)
def gpu():
 while True:
  rows=[tuple(map(int,x.split(','))) for x in subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines()]
  z=[x for x in rows if x[1]>=16000]
  if z:return min(z,key=lambda x:(x[2],-x[1]))[0]
  print(json.dumps({'event':'waiting_gpu'}),flush=True);time.sleep(60)
for g in 'ABC':
 for s in [42,1234,2025]:
  out=RUN/f'{g}_seed{s}';out.mkdir(exist_ok=True)
  if (out/'DONE').exists():continue
  env=os.environ.copy();env.update({'CUDA_VISIBLE_DEVICES':str(gpu()),'PYTHONPATH':str(ROOT)+':'+str(ROOT/'experiments'),'JAX_PLATFORMS':'cpu','XLA_PYTHON_CLIENT_PREALLOCATE':'false','TMPDIR':str(RUN/'tmp')});(RUN/'tmp').mkdir(exist_ok=True)
  h,l=(384,4) if g=='B' else (256,2)
  cmd=['/data2/cuiyuehan/venvs/clrs-new/bin/python','-u',str(ROOT/'experiments/train_insertion.py'),'--group',g,'--seed',str(s),'--device','cuda','--hidden',str(h),'--layers',str(l),'--heads','16','--out',str(out)]
  print(json.dumps({'event':'started','group':g,'seed':s}),flush=True)
  with (out/'console.log').open('a') as f:
   rc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
  print(json.dumps({'event':'finished','group':g,'seed':s,'returncode':rc}),flush=True)
  if rc: (out/'FAILED').write_text(str(rc));raise SystemExit(rc)
