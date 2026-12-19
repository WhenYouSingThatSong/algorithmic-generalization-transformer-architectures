"""Lossless compact tables, not model outputs resampled or rounded. Restore with readbundle()."""
import hashlib,base64,lzma,sys,json
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def get(task):
    f=root/'survey01/sites.csv'
    assert sha(f)=='9d3813c5660df757a71eae6963b378d4612835978453a2f3470257a0098ed205'
    sites=pd.read_csv(f)
    return sites[sites.task==task].reset_index(drop=True)
def pack(task,dest):
    sites=get(task);cases=[];tab=[];receipts=[]
    for a in ['C','D1','D2','D3']:
        for sd in [7,42,1234,2024,2025,2026,7777]:
            sub=root/'run01'/f'{a}-{sd}'
            f=sub/(task+'.csv');df=pd.read_csv(f).sort_values('sid').reset_index(drop=True)
            assert df.sid.equals(sites.sid)
            w=pd.read_csv(sub/'weight.csv').iloc[0]
            assert w.arm==a and w.seed==sd
            cases.append([a,sd]);tab.append(df.to_numpy().astype('<i2'))
            receipts.append(dict(arm=a,seed=sd,task=task,file_sha=sha(f),rows=len(df),model=w.sha))
    mat=np.stack(tab);dd=mat-mat[:1]
    dd[0]=mat[0]
    # Column-major deltas across weights. Restore first row of matrices exactly.
    payload=lzma.compress(dd.transpose(2,0,1).astype('<i2').tobytes(),preset=5)
    dest.mkdir(exist_ok=True)
    with (dest/(task+'.json')).open('x') as f:
        json.dump(dict(columns=list(df),cases=cases,receipts=receipts,shape=list(mat.shape),
          sha=hashlib.sha256(mat.tobytes()).hexdigest(),delta=base64.b64encode(payload).decode()),f)
    assert np.array_equal(decode(dest,task)[1],mat)
    print(task,mat.shape,len(payload))
def decode(dest,task):
    r=json.loads((dest/(task+'.json')).read_text())
    n,m,k=r['shape']
    dd=np.frombuffer(lzma.decompress(base64.b64decode(r['delta'])),dtype='<i2').reshape(k,n,m).transpose(1,2,0)
    x=dd.copy();x[1:]+=dd[:1]
    assert hashlib.sha256(x.tobytes()).hexdigest()==r['sha']
    return r,x
def readbundle(task):
    r,x=decode(root/'packed',task)
    return pd.concat([pd.DataFrame(x[i],columns=r['columns']).assign(arm=a,seed=sd) for i,(a,sd) in enumerate(r['cases'])],ignore_index=True).merge(get(task),on='sid',validate='many_to_one')
if __name__=='__main__':
    for k in sys.argv[1:]:pack(k,root/'packed')
