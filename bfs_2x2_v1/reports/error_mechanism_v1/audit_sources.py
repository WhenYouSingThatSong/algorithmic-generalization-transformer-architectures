import json,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[2]
out=ROOT/'source_audit';out.mkdir(exist_ok=True)
records=[]
for capacity in ['2L256','4L384']:
    for group in 'ABCD':
        for seed in [42,1234,2025]:
            name=f'{capacity}_{group}_seed{seed}';p=REPO/'bfs_2x2_v1/runs'/name
            config=json.loads((p/'config.json').read_text());ck=p/'last.pt'
            assert config['capacity']==capacity and config['group']==group and config['run']['seed']==seed
            assert config['latent']==('discrete' if group in 'AB' else 'continuous')
            records.append(dict(model=name,checkpoint=str(ck),bytes=ck.stat().st_size,mtime_ns=ck.stat().st_mtime_ns,config=config))
(out/'FORMAL_MODEL_MANIFEST.json').write_text(json.dumps(records,indent=2))
sources={}
for rel in ['bfs_2x2_v1/models/looped_bfs.py','Simtransformer/simtransformer/model_base.py','bfs_2x2_v1/core/semantics.py','bfs_2x2_v1/core/evaluation.py','bfs_2x2_v1/core/contract.py','bfs_2x2_v1/core/data.py']:
    p=REPO/rel;data=p.read_bytes();dest=out/rel.replace('/','__');dest.write_bytes(data)
    sources[rel]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
paths={p:(REPO/p).is_dir() for p in ['bfs_2x2_v1/reports/formal_test_v1','bfs_2x2_v1/reports/state_transition_v1','reports/bfs_steering_v1','reports/bfs_phase5','reports/bfs_phase6']}
(out/'SOURCE_AUDIT.json').write_text(json.dumps(dict(paths=paths,sources=sources),indent=2));print('AUDIT_COMPLETE',len(records),paths,flush=True)
