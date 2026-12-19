"""Exploratory check on the same frozen EQ vectors. Consecutive distinct reference states only."""
from common import *
def load(tag,seed,n,path):
    m,z=read(path/'seq'/f'{tag}-{seed}-{n}.npz',['h','y','logits','x'])
    assert not m['diff']
    r=np.arange(4,n-4)
    return (m['weight'],set(map(tuple,z['x'])),z['h'][:,r-1,-1].reshape(-1,256),
            z['logits'][:,r-1].reshape(256*len(r),-1),np.column_stack([z['y'][:,r+d].ravel() for d in [-1,0,1]]))
for task,k in [('KG',100),('FSC',16),('Poly',11)]:
    for seed in [17,18,19]:
        a=load(task,seed,15,new)
        b=load(task,seed,32,old)
        assert a[0]==b[0] and not (a[1]&b[1])
        y=b[4]
        Y=np.hstack([one(v,k) for v in a[4].T])
        pred=[ridge(a[j],Y,b[j]).reshape(-1,3,k).argmax(-1)==y for j in [2,3]]
        for i in [0,1]:
            use=y[:,i]!=y[:,i+1]
            raw=b[3].argmax(-1)
            native=use&(raw==y[:,i+1])
            h,l=pred
            put('joint',task=task,seed=seed,left=i-1,N=use.sum(),native_right=native.sum(),
                h_left=(use&h[:,i]).sum(),h_right=(use&h[:,i+1]).sum(),
                h_both=(use&h[:,i]&h[:,i+1]).sum(),log_both=(use&l[:,i]&l[:,i+1]).sum(),
                native_right_h_left=(native&h[:,i]).sum(),native_right_log_left=(native&l[:,i]).sum())
flush()
print((out/'joint.csv').read_text(),end='')
