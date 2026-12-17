"""Run from repository root. New output directory per run; no parameter updates."""
import sys, os, json, gzip, hashlib, time
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(5)

torch.set_grad_enabled(False)
root=Path(sys.argv[1])
root.mkdir(exist_ok=True)
def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f):
    return json.loads(Path(f).read_text())
def save(name,meta,**kw):
    for k,a in kw.items():
        assert np.isfinite(a).all(),k
    p=root/(name+'.npz')
    with p.open('xb') as out:
        np.savez(out,**kw)
    meta.update(sha256=sha(p),script=sha(__file__),torch=str(torch.__version__),device="cpu")
    with p.with_suffix('.json').open('x') as f:
        json.dump(meta,f,indent=2)
    print(name,meta.get('diff'),round(time.monotonic()-start,2),flush=True)
start=time.monotonic()

sys.path.insert(0,'tools/c_hard_graphs')
from recovery_graphs import family
from research_probes import encode,decoded
from runtime import Runtime
for seed in (42,1234):
    key=f'C_s{seed}'
    spec=read('docs/records/2026-11-20/inline-rebinding/rebinding-identity.json')['models'][key]['model']
    assert spec['family']=='C' and 'epoch=143-' in spec['path']
    spec['path']='tmp/'+spec['path'].split('/tmp/')[1]
    rt=Runtime(spec,'cpu')
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(5)
    for gid in range(*map(int,sys.argv[2:4])):
        for size in (32,64,128):
            for dep in (4,10):
                filename=f'{size}-{dep}-{gid}'
                original=Path('tmp/analysis/original-c-recovery-v1/formal')/key/(filename+'.json.gz')
                with gzip.open(original,'rt') as f:
                    g=json.load(f)
                graph=family(gid,size,dep)[0][0]
                nodes=graph['nodes']
                assert nodes==g['nodes']
                pos=[v['pos'] for v in nodes]
                x=encode(rt,[graph])
                labels=x[0,pos,:3].numpy()
                y=np.array([v['truth'] for v in nodes])
                due=np.array([v['depth']+1 for v in nodes])
                h=rt.init(x)
                H=[];L=[];P=[]
                for r in range(dep+25):
                    h,z,_=rt.forward(h)
                    H.append(h[0,pos].numpy())
                    L.append(z[3][0,pos].numpy())
                    P.append(decoded(z,pos)[0].numpy())
                p=np.stack(P)
                ok=(p[:,:,:3]==labels).all(2)&(p[:,:,3]==y)
                t,u=np.where(ok[:-2]&(np.arange(1,len(p)-1)[:,None]>=due)&(p[1:-1,:,3]<23)&(p[1:-1,:,3]!=y))
                found={(int(i+2),int(j),int(p[i+1,j,3])) for i,j in zip(t,u)}
                former={(e['t'],e['u'],e['wrong']) for e in g['natural']}
                meta=dict(task='DAG',seed=seed,weight=spec['sha256'],archive=sha(original),file=filename,
                          expected=len(former),now=len(found),diff=len(former^found),pos=pos,parents=[v['parents'] for v in nodes])
                save(f'DAG-{seed}-{filename}',meta,pred=p,logits=np.stack(L),h=np.stack(H),y=y,due=due,labels=labels)
