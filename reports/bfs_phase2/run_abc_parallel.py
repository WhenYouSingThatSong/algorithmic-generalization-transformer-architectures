"""Adopt the existing B job; schedule pending ABC jobs without duplicate writers."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/new')
RUN = ROOT/'runs/bfs_paper_aligned_v1'
sys.path.insert(0, str(ROOT/'experiments'))
from run_bfs_aligned import summarize

def event(**kw):
    print(json.dumps(dict(time=time.time(), **kw)), flush=True)

def live_jobs():
    jobs = {}
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            argv=(p/'cmdline').read_bytes().decode().split('\0')
            if not any(x.endswith('/clrs_bfs_aligned.py') or x=='experiments/clrs_bfs_aligned.py' for x in argv):
                continue
            group=argv[argv.index('--group')+1]
            seed=int(argv[argv.index('--seed')+1])
            env=(p/'environ').read_bytes().decode().split('\0')
            gpu=next(int(x.split('=',1)[1]) for x in env if x.startswith('CUDA_VISIBLE_DEVICES='))
            jobs[(group,seed)]=(int(p.name),gpu)
        except (OSError, ValueError, StopIteration):
            continue
    return jobs

def main():
    lock=(RUN/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    children={}
    targets=[(g,s) for g in 'ABC' for s in (42,1234,2025)]
    event(event='parallel_queue_started', adopted=live_jobs().__repr__(), max_jobs=4)
    while True:
        for key,(proc,log) in list(children.items()):
            rc=proc.poll()
            if rc is not None:
                log.close(); del children[key]
                event(event='child_exit',group=key[0],seed=key[1],returncode=rc)
                if rc:
                    (RUN/f'{key[0]}_seed{key[1]}'/'FAILED').write_text(str(rc))
        jobs=live_jobs()
        missing=[k for k in targets if not (RUN/f'{k[0]}_seed{k[1]}'/'DONE').exists()]
        if not missing:
            summarize(); event(event='ABC_PARALLEL_FINISHED'); return
        pending=[k for k in missing if k not in jobs and not (RUN/f'{k[0]}_seed{k[1]}'/'FAILED').exists()]
        # A vanished adopted job without DONE must be reviewed, not silently rerun.
        pending=[k for k in pending if k != ('B',1234)]
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        occupied={gpu for _,gpu in jobs.values()}
        choices=sorted([tuple(map(int,l.split(','))) for l in raw.strip().splitlines()], key=lambda r:(r[2],-r[1]))
        choices=[r for r in choices if r[0] not in occupied and r[1]>=24000]
        for key,row in zip(pending,choices[:max(0,4-len(jobs))]):
            group,seed=key; gpu=row[0]
            out=RUN/f'{group}_seed{seed}';out.mkdir(exist_ok=True)
            env=os.environ.copy()
            tmp=ROOT/'runs/bfs_phase2_v1/tmp';tmp.mkdir(exist_ok=True)
            env.update(CUDA_VISIBLE_DEVICES=str(gpu), TMPDIR=str(tmp), JAX_PLATFORMS='cpu',
                       XLA_PYTHON_CLIENT_PREALLOCATE='false',OMP_NUM_THREADS='2',WANDB_MODE='offline')
            log=(out/'console.log').open('a')
            proc=subprocess.Popen([sys.executable,'-u',str(ROOT/'experiments/clrs_bfs_aligned.py'),
                '--group',group,'--seed',str(seed),'--out',str(out)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            children[key]=(proc,log)
            event(event='training_started',group=group,seed=seed,gpu=gpu,pid=proc.pid)
        summarize()
        time.sleep(30)

if __name__=='__main__':
    main()
