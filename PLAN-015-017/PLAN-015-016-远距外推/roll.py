"""All complete graph histories. The same graph and seed are reused across conditions."""
from models import *
from concurrent.futures import ProcessPoolExecutor
import time, os
splits='id idb0 sparse depth20 depth32 sparse128 depth48 sparse512 width12 width16 width24 sparse64 sparse256 degree6 degree10 low high joint32 sparse512b0 depth52 depth64'.split()
def rollout(m,L):
    # Do not mix cutoffs. First eight graphs are chosen before running models.
    for start,end,ext in [(0,8,100),(8,len(L),12)]:
        q=sorted(L[start:end],key=lambda e:(e.depth,len(e.weights)))
        while q:
            b=1
            while b<len(q) and (b+1)*max(len(e.weights) for e in q[:b+1])<=930 and q[b].depth<=q[0].depth+1:b+=1
            B=q[:b];q=q[b:]
            y=predict(m,B,max(e.depth for e in B)+ext)
            for j,e in enumerate(B):
                yield str(e.seed),y[:e.depth+ext,j,:len(e.weights)].astype(np.int16)
def run(key):
    arm,sd=key.split('_');start=time.monotonic()
    m,h=get(arm,int(sd));assert read(ROOT/'verified.json')[key]==h
    out=ROOT/'traces'/key;out.mkdir(exist_ok=True)
    for name in splits:
        dest=out/(name+'.npz')
        L=readset(name,True)
        if name!='depth64':assert all(e.distance.max()<144 for e in L),name
        if dest.exists():
            with np.load(dest) as z:assert len(z.files)==len(L)
            continue
        pred=dict(rollout(m,L));assert len(pred)==len(L)
        with dest.with_suffix('.pending').open('wb') as f:np.savez_compressed(f,**pred)
        os.replace(dest.with_suffix('.pending'),dest)
        print(key,name,round(time.monotonic()-start,1),flush=True)
    return key
if __name__=='__main__':
    assert len(read(ROOT/'verified.json'))==56
    (ROOT/'traces').mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        keys=[f'{a}_{sd}' for a in arms for sd in SEEDS]
        assert set(keys)==set(read(ROOT/'verified.json'))
        assert list(pool.map(run,keys))==keys
    print('complete',flush=True)
