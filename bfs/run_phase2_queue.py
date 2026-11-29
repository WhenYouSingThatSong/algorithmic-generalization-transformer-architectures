import json, os, subprocess, time
from pathlib import Path
ROOT=Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/new')
BASE=ROOT/'runs/bfs_paper_aligned_v1'; OUT=ROOT/'runs/bfs_phase2_v1'
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'phase2_plan.json').write_text(json.dumps({'groups':['AL','D'],'seeds':[42,1234,2025],'wait_for':'bfs_paper_aligned_v1 all existing runs','train_config':'100 epochs, 156300 updates, batch32, shared fixed data','C_source':'existing bfs_paper_aligned_v1 C runs'},indent=2))
def status():
    return all((BASE/f'{g}_seed{s}'/'DONE').exists() for g in 'ABC' for s in [42,1234,2025])
def gpu():
    while True:
        out=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        rows=[tuple(map(int,x.split(','))) for x in out.strip().splitlines()]
        choices=[x for x in rows if x[1]>=24000]
        if choices:
            return min(choices,key=lambda x:(x[2],-x[1]))[0]
        print(json.dumps({'event':'waiting_for_phase2_gpu','minimum_free_mib':24000}),flush=True)
        time.sleep(60)
while not status():
    failed=[str(p) for p in BASE.glob('*/FAILED')]
    if failed:
        (OUT/'BLOCKED').write_text('Existing queue failed: '+','.join(failed)); raise SystemExit(2)
    print(json.dumps({'event':'waiting_existing_ABC','time':time.time()}),flush=True); time.sleep(60)
for group in ['AL','D']:
  for seed in [42,1234,2025]:
    out=OUT/f'{group}_seed{seed}'; out.mkdir(exist_ok=True)
    if (out/'DONE').exists(): continue
    env=os.environ.copy(); env.update({'CUDA_VISIBLE_DEVICES':str(gpu()),'TMPDIR':str(OUT/'tmp'),'JAX_PLATFORMS':'cpu','XLA_PYTHON_CLIENT_PREALLOCATE':'false','OMP_NUM_THREADS':'2','WANDB_MODE':'offline'})
    (OUT/'tmp').mkdir(exist_ok=True)
    cmd=[str(Path('/data2/cuiyuehan/venvs/clrs-new/bin/python')),'-u',str(ROOT/'bfs/clrs_bfs_phase2.py'),'--group',group,'--seed',str(seed),'--out',str(out)]
    print(json.dumps({'event':'phase2_training_started','group':group,'seed':seed}),flush=True)
    with (out/'console.log').open('a') as log:
      rc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
    if rc:
      (out/'FAILED').write_text(str(rc)); raise SystemExit(rc)
print('PHASE2_QUEUE_FINISHED',flush=True)

