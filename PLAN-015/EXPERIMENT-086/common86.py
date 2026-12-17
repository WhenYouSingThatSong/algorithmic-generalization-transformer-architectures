from pathlib import Path
import sys, json, csv, hashlib
from collections import defaultdict
import numpy as np
A=Path("tmp/plan015-obs-c-v1")
B=Path("tmp/plan015-probe-c-v1")
D=Path("tmp/plan015-c-086")
out=D/sys.argv[1]
out.mkdir()
def sha(p):
    s=hashlib.sha256()
    with p.open('rb') as f:
        for v in iter(lambda:f.read(1<<21),b''):s.update(v)
    return s.hexdigest()
tables=defaultdict(list)
def put(k,**r):
    tables[k].append({key:round(float(v),7) if isinstance(v,(float,np.floating)) else v for key,v in r.items()})
def flush():
    with (out/'checksums.txt').open('x') as log:
        for k,rows in tables.items():
            f=out/(k+'.csv')
            with f.open('x',newline='') as s:
                w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n')
                w.writeheader()
                w.writerows(rows)
            print(f.name,len(rows),sha(f),file=log)
    print((out/'checksums.txt').read_text(),flush=True)
def read(f,keys):
    m=json.loads(f.with_suffix('.json').read_text())
    assert m["sha256"]==sha(f)
    with np.load(f) as z:a={k:z[k] for k in keys.split()}
    put('sources',file=str(f),model=m['weight'],digest=m['sha256'],meta=sha(f.with_suffix('.json')),diff=m['diff'])
    return m,a
def med(x):return float(np.median(x)) if len(x) else ''

import torch
torch.set_num_threads(5)
torch.set_grad_enabled(False)
sys.path.insert(0,'PLAN-012')
from beyond_tasks.eq_eval import load
from beyond_tasks.eq_edit import check_world
calpath=B/'seq_v2/calibration.csv'
assert sha(calpath)=='7e8b859d6db76edf36c527f2c843b4dd5e28c9aecd8ac4e40c3829d890ca0d5b'
def capture(tag,s,n,base,weight):
    m,z=read(base/'seq'/f'{tag}-{s}-{n}.npz','h logits x y')
    assert m['diff']==0 and m['weight']==weight
    z['eq']=z['h'][:,:,-1]
    z['raw']=z['logits'].argmax(-1)
    return z
def advance(model,x,h,steps=2):
    if len(x)>32:
        return np.vstack([advance(model,x[i:i+32],h[i:i+32],steps) for i in range(0,len(x),32)])
    # Resume all tokens after round r, with the original input reinjected on each pass.
    X=torch.tensor(np.concatenate([x,np.full((len(x),1),model.eq)],axis=1),dtype=torch.long)
    emb=model.embedding(X)
    a=torch.as_tensor(h)
    preds=[]
    for _ in range(steps):
        a=a+emb
        for block in model.blocks:a=block(a,None)
        a=model.final_norm(a)
        preds.append(model.readout(a[:,-1]).argmax(-1).numpy())
    return np.stack(preds,1)

def init(tag,s,root):
    folder={'KG':'kg-r8-d8','Poly':'poly-11'}[tag]
    path=Path(f'tmp/runs/plan012-runs/c{s}/{folder}/model.pt')
    _,w,model=load(path,'cpu')
    check_world(w)
    model.eval()
    z=capture(tag,s,32,root,sha(path))
    assert np.all(w.transitions.numpy()[z['y'][:,:-1],z['x'][:,1:]-w.operator_offset]==z['y'][:,1:])
    return model,w,z
def roll(model,x,T):
    hs=[];ps=[]
    for i in range(0,len(x),32):
        a=torch.as_tensor(x[i:i+32])
        _,h=model(a,torch.full((len(a),),x.shape[1]),rounds=T,return_states=True)
        hs.append(h.transpose(0,1).numpy())
        ps.append(model.readout(h[:,:,-1]).argmax(-1).numpy().T)
    return np.concatenate(hs),np.concatenate(ps)
def trace(w,x):
    a=x.copy()
    for i in range(1,x.shape[1]):a[:,i]=w.transitions.numpy()[a[:,i-1],x[:,i]-w.operator_offset]
    return a
def transplant(h,g,idx):
    a=h.copy();a[:,idx]=g[:,idx]
    return a

model,w,z=init('Poly',19,A)
weight=sha(Path('tmp/runs/plan012-runs/c19/poly-11/model.pt'))
assert weight=='40cbe05b3d5f4e1d16352e69d0c8b6ba8e397ef38044b5b8617927f39cc40768'
dev=capture('Poly',19,32,B,weight)
def make(n,seed):
    return np.random.default_rng(seed).integers(1,11,(n,32),dtype=np.int32).astype('int64')
x=make(2048,861216)
assert len(set(map(tuple,np.vstack([x,z['x'],dev['x'],make(512,851216),make(1024,851217)]))))==4096
y=trace(w,x)
assert np.all(y[:,1:]==(y[:,:-1]*x[:,1:]+1)%11)
target=np.column_stack((y,y[:,-1]))
def readcsv(fn):
    with fn.open() as fp:return list(csv.DictReader(fp))
def dataset():
    p0=D/'base'
    for line in (p0/'checksums.txt').read_text().splitlines():
        f,n,h=line.split()
        assert sha(p0/f)==h
    p=np.array([[int(v) for v in r['pred'].split()] for r in readcsv(p0/'episodes.csv')])
    return p,readcsv(p0/'pairs.csv')
def pairs(label,pairlist):
    return (np.array([int(v[k]) for v in pairlist if v[label]!='-1']) for k in [label,'t'])
def capture_round(X,H):
    tokens=torch.tensor(np.column_stack([X,np.full(len(X),model.eq)]))
    a=torch.as_tensor(H)+model.embedding(tokens)
    for block in model.blocks[:2]:a=block(a,None)
    return a
