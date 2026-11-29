"""Read original sources, write an independent audit snapshot only."""
import os
os.environ['OMP_NUM_THREADS']='2'
import io,json,hashlib,zipfile,itertools
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
import torch

ROOT=Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/algorithmic-generalization-transformer-architectures')
OUT=ROOT/'bfs_2x2_v1/reports/state_transition_v1'
FORMAL=Path('bfs_2x2_v1/reports/formal_test_v1')
PILOT=Path('reports/bfs_steering_v1')
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    paths=[FORMAL/p for p in ['manifest.json','audit_runs.json','LOOP_TRANSITIONS.csv']]
    paths += [Path('bfs_2x2_v1/data/recovery_plan_manifest.json'),Path('bfs_2x2_v1/analysis/formal_test_v1/evaluate_one.py'),Path('bfs_2x2_v1/models/looped_bfs.py'),Path('bfs_2x2_v1/core/recovery.py')]
    paths += [PILOT/p for p in ['STEERING_SPLIT_MANIFEST.json','STEERING_RESULTS.csv','STEERING_CONTROLS.csv','STEERING_STATUS.json','STEERING_PROTOCOL.md','STEERING_PILOT_REPORT.md','steering_pilot.py','STEERING_FINAL_VALIDATION.json','STEERING_SIGN_SPECIFICITY.csv']]
    for c,g,s in itertools.product(['2L256','4L384'],'ABCD',[42,1234,2025]):
        run=f'{c}_{g}_seed{s}'
        paths += [Path('bfs_2x2_v1/runs')/run/p for p in ['config.json','DONE']]
        paths += [FORMAL/'raw'/run/'DONE']
        paths += [FORMAL/'raw'/run/p for n in [32,64,128] for p in [f'n{n}_graphs.npz',f'n{n}_loops.json',f'recovery_n{n}.json']]
    for g in 'DABC':
        paths += [PILOT/f'4L384_{g}_seed42'/p for p in ['per_graph_metrics.npz','FROZEN_SELECTION.json','ACTIVATION_AUDIT.json','DONE']]
    contents={};records=[];failures=[]
    def read(p):return p,(ROOT/p).read_bytes()
    with ThreadPoolExecutor(max_workers=10) as pool:
        fs={pool.submit(read,p):p for p in paths}
        for i,f in enumerate(as_completed(fs)):
            try:
                p,b=f.result();contents[str(p)]=b
                records.append(dict(path=str(ROOT/p),archive_path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
            except Exception as e:failures.append(dict(path=str(ROOT/fs[f]),error=repr(e)))
            if (i+1)%40==0:print('SNAPSHOT_READ',i+1,len(paths),flush=True)
    manifest=json.loads(contents[str(FORMAL/'manifest.json')])
    for n in [32,64,128]:
        spec=next(x for x in manifest['test_data'] if x['split']==f'test_n{n}')
        p=ROOT/spec['path'];raw=p.read_bytes();digest=hashlib.sha256(raw).hexdigest()
        assert digest==spec['sha256'],f'data checksum mismatch {n}'
        loaded=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False)['data']
        data={k:v.cpu().numpy() for k,v in loaded.items() if k in ['adj','s','out','final_reach']}
        b=io.BytesIO();np.savez_compressed(b,**data);contents[f'datasets/n{n}.npz']=b.getvalue()
        records.append(dict(path=str(p),archive_path=f'datasets/n{n}.npz',bytes=len(raw),sha256=digest,transformation='torch data fields adj,s,out,final_reach to numpy; unchanged values'))
        print('DATASET_VERIFIED',n,{k:list(v.shape) for k,v in data.items()},flush=True)
    checkpoint_stats=[]
    for rec in json.loads(contents[str(FORMAL/'audit_runs.json')])['runs']:
        p=ROOT/'bfs_2x2_v1/runs'/rec['run']/'last.pt'
        st=p.stat();checkpoint_stats.append(dict(run=rec['run'],path=str(p),bytes=st.st_size,mtime_ns=st.st_mtime_ns,recorded_sha256=rec['checkpoint_sha256'],hash_recomputed=False))
    contents['SOURCE_MANIFEST.json']=json.dumps(dict(root=str(ROOT),sources=records,failures=failures,checkpoints=checkpoint_stats),indent=2).encode()
    with zipfile.ZipFile(OUT/'source_snapshot.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name,b in contents.items():z.writestr(name,b)
    (OUT/'SOURCE_MANIFEST.json').write_bytes(contents['SOURCE_MANIFEST.json'])
    print('SNAPSHOT_COMPLETE',len(records),'failures',failures,'zip_bytes',(OUT/'source_snapshot.zip').stat().st_size,flush=True)

if __name__=='__main__':main()
