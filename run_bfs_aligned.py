"""One memory-bounded worker; nine aligned BFS runs and automatic evaluation."""
import fcntl
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/bfs_paper_aligned_v1'


def select_gpu():
    while True:
        result=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        rows=[tuple(map(int,line.split(','))) for line in result.strip().splitlines()]
        choices=[r for r in rows if r[1]>=24000]
        if choices: return min(choices,key=lambda r:(r[2],-r[1]))[0]
        print(json.dumps(dict(event='waiting_for_gpu',minimum_free_mib=24000)),flush=True)
        time.sleep(30)


def summarize():
    groups={}
    for p in RUN.glob('*/evaluation.json'):
        for rec in json.loads(p.read_text()):
            for protocol,row in [('depth',rec['depth_budget'])]+[('fixed',r) for r in rec['fixed_budgets']]:
                groups.setdefault((rec['group'],rec['n'],protocol,row['loops']),[]).append(row)
    results=[]
    for key,rows in sorted(groups.items()):
        result=dict(zip(['group','n','protocol','loops'],key)); result['seeds_completed']=len(rows)
        for metric in ['node_acc','graph_acc','reach_acc','joint_graph_acc']:
            values=[r[metric] for r in rows]
            result[metric]=dict(mean=statistics.mean(values),sample_std=statistics.stdev(values) if len(values)>1 else None)
        results.append(result)
    (RUN/'summary.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    RUN.mkdir(parents=True,exist_ok=True)
    lock=(RUN/'queue.lock').open('w'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ['JAX_PLATFORMS']='cpu'; os.environ['XLA_PYTHON_CLIENT_PREALLOCATE']='false'
    os.environ['OMP_NUM_THREADS']='2'; os.environ['WANDB_MODE']='offline'
    gpu=select_gpu(); env=os.environ.copy(); env['CUDA_VISIBLE_DEVICES']=str(gpu)
    print(json.dumps(dict(event='checks_started',gpu=gpu)),flush=True)
    with (RUN/'checks.log').open('w') as log:
        rc=subprocess.run([sys.executable,'-u',str(ROOT/'experiments/test_bfs_aligned.py')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
    if rc:
        (RUN/'BLOCKED').write_text('Architecture/data checks failed'); sys.exit(rc)
    (RUN/'BLOCKED').unlink(missing_ok=True)
    for group in 'ABC':
        for seed in [42,1234,2025]:
            out=RUN/f'{group}_seed{seed}'; out.mkdir(exist_ok=True)
            if (out/'DONE').exists(): continue
            gpu=select_gpu(); env['CUDA_VISIBLE_DEVICES']=str(gpu)
            print(json.dumps(dict(event='training_started',group=group,seed=seed,gpu=gpu)),flush=True)
            with (out/'console.log').open('a') as log:
                rc=subprocess.run([sys.executable,'-u',str(ROOT/'experiments/clrs_bfs_aligned.py'),
                    '--group',group,'--seed',str(seed),'--out',str(out)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
            if rc:
                (out/'FAILED').write_text(str(rc)); sys.exit(rc)
            summarize()
    print('QUEUE_FINISHED',flush=True)
