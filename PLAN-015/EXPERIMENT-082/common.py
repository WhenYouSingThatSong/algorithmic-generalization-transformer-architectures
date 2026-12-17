"""Frozen-C analyses. Start from repository root. Matrix rows are observations, never independent trials."""
import os,sys,csv,hashlib,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
old=Path("tmp/plan015-obs-c-v1")
new=Path("tmp/plan015-probe-c-v1")
out=new/sys.argv[1]
out.mkdir()
tables=defaultdict(list)
def sha(f):
    a=hashlib.sha256()
    with open(f,'rb') as s:
        for block in iter(lambda:s.read(4<<20),b''):a.update(block)
    return a.hexdigest()
def put(tab,**row):
    tables[tab].append({k:round(float(v),7) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
def read(f,fields=None):
    m=json.loads(f.with_suffix('.json').read_text())
    assert m['sha256']==sha(f)
    with np.load(f) as z:
        a={k:z[k] for k in fields or z.files}
    put('sources',path=str(f),identity=m['weight'],sha=m['sha256'],meta=sha(f.with_suffix('.json')),diff=m['diff'])
    return m,a
def flush():
    for k,rows in tables.items():
        p=out/(k+'.csv')
        with p.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
        print(k,len(rows),sha(p),flush=True)
def norm(x):return np.linalg.norm(x,axis=-1)
def cos(x,y):
    a=norm(x)*norm(y)
    return np.divide((x*y).sum(-1),a,out=np.full_like(a,np.nan),where=a>1e-10)
def med(v):
    v=np.asarray(v)
    return np.nanmedian(v) if np.isfinite(v).any() else ''
def stdfit(X):
    x=np.asarray(X,dtype=np.float64)
    return x.mean(0),np.maximum(x.std(0),1e-5)
def ridge(X,Y,Z,reg=.1):
    # Fixed regularization. Each feature centered and scaled using only fitting questions.
    m,s=stdfit(X)
    A=np.clip((X-m)/s,-12,12)
    B=np.clip((Z-m)/s,-12,12)
    b=Y.mean(0)
    return B@np.linalg.solve(A.T@A+np.eye(A.shape[1])*(len(X)*reg),A.T@(Y-b))+b
def score(y,s,grp,train,**meta):
    assert len(y)==len(grp)==len(s)
    good=(len(set(y))==2 and np.all(np.isfinite(s)) and len(set(train))==2)
    if good:
        a=roc_auc_score(y,s);pr=average_precision_score(y,s)
        # Within-graph comparisons. Do not pool between graph difficulty levels.
        def auc(u,v):
            from scipy.stats import rankdata
            k=u.sum()
            return (rankdata(v)[u].sum()-k*(k+1)/2)/(k*(len(u)-k))
        macro=[]
        for g in np.unique(grp):
            i=grp==g
            if 0<y[i].sum()<i.sum():macro.append(auc(y[i],s[i]))
    else:a=pr='';macro=[]
    put('forecast',**meta,train=len(train),train_pos=int(train.sum()),test=len(y),positive=int(y.sum()),positive_graphs=len(np.unique(grp[y])),
        share=y.mean() if len(y) else '',auc=a,ap=pr,comparable=len(macro),macro=np.mean(macro) if macro else '')
def soft(x):
    a=np.exp(x-x.max(-1,keepdims=True))
    return a/a.sum(-1,keepdims=True)
def columns(*v):return np.column_stack(v).astype('f')
def one(y,k):return np.eye(k,dtype='f')[y]
