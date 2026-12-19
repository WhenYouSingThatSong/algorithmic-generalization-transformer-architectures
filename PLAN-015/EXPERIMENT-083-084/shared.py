from pathlib import Path
import sys, json, csv, hashlib
from collections import defaultdict
import numpy as np
A=Path("tmp/plan015-obs-c-v1")
B=Path("tmp/plan015-probe-c-v1")
D=Path("tmp/plan015-c-083")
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
def fit(x,y):
    mu=x.mean(0,dtype='d');sd=np.maximum(x.std(0,dtype='d'),1.e-5)
    X=np.clip((x-mu)/sd,-12,12)
    b=y.mean(0,dtype='d')
    w=np.linalg.solve(X.T@X+len(x)*.1*np.eye(X.shape[1]),X.T@(y-b))
    return lambda z: np.clip((z-mu)/sd,-12,12)@w+b
