from common import *
from time import monotonic
import os
import common
old=here.parent/'plan015-expanded088-v1'/'natural01'/'full500.csv'
assert sha(old)=='ac13cd00eefff1ae7e6bffbb35803489fb0dca53e3e0408c4c63d1d899f17844'
assert sha(Path('PLAN-014/stage1_model.py'))=='a569f832ff3a55c18e802ada5e45b486ce5ad62c76c41b228445eaa8754d4d2a'
pin={(r['split'],r['arm'],int(r['seed'])):r for r in csv.DictReader(old.open())}
def history(k,a,sd,G):
    row=pin[k,a,sd]
    f=Path(row['path']);assert sha(f)==row['fr_sha']
    with np.load(f) as d:
        return {e.seed:histpred(e,d[str(e.seed)]) for e in G}
def histpred(e,q):
    a=np.where(q[:,:,1]>0,q[:,:,0].astype(np.int16),-1);a[:,e.source]=e.base
    return np.vstack((e.distance[0],a)).astype(np.int16)
def stop(e,k):return int(e.depth)+(12 if k=='sparse' else 4)
def ref(e,t):return e.distance[min(e.depth,t)]
def load(a,sd):
    common.arm=a
    M=model(a,sd)
    row=tables['weights'][-1]
    assert all(pin[k,a,sd]['sha256']==row['sha'] for k in tasks)
    save('model.csv',[row])
    return M
def run(step,ver):
    a=sys.argv[2];sd=int(sys.argv[3]);sm='smoke' in str(out)
    ts=monotonic();M=load(a,sd)
    for k in tasks:
        G=pool(k)
        assert len(G)==(500 if k=='depth20' else 468)
        step(M,k,G,a,sd,sm)
        print(ver,k,a,sd,round(monotonic()-ts,1),flush=True)
    print('finished',ver,a,sd,flush=True)
def hard(z,x):
    return torch.where(x.source,x.base[:,None].long(),decision(z))
def target(L,t):
    return torch.tensor(np.stack([np.pad(ref(e,t),(0,max(len(f.neighbors) for f in L)-len(e.neighbors)),constant_values=-1) for e in L])).long()
def teacher(M,L,t,h):
    d=target(L,t);r=(d>=0).float()
    return M.fields_from_distance(d.float(),r),r,h
