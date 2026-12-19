"""Check persisted samples with original scalar simulator, including predecessor bits."""
from bench import *
from simulator import clean_trace
import statistics as st
from concurrent.futures import ProcessPoolExecutor
def signature(u,w,s):
    h=hashlib.sha256(str(s).encode())
    v,k=(w>0).nonzero()
    arr=np.stack([v,u[v,k],w[v,k]],1)
    h.update(arr[np.lexsort((arr[:,1],arr[:,0]))].astype('<i4').tobytes())
    return h.hexdigest()
def verify(name):
    with (ROOT/'bank'/(name+'.csv')).open() as f:rows=list(csv.DictReader(f))
    marks=[];tot=0;elig=0;maximum=0;novel=0;over=0;revs=0
    with np.load(ROOT/'bank'/(name+'.npz')) as d:
        for r in rows:
            u,w,z,bits=[d[k+r['seed']] for k in 'uwzp']
            s,n,h,b=map(int,[r[k] for k in ('source','n','H','b')])
            E=tuple(sorted((int(u[v,k]),int(v),int(w[v,k])) for v,k in zip(*(w>0).nonzero())))
            g=Graph(n,s,b,E)
            assert np.all(w<=5) and u.shape==(n,max(5,int(r['maxdeg'])))
            assert np.all(u[w==0]==-1)
            marks.append(signature(u,w,s))
            t=clean_trace(g)
            Y=np.array([[-1 if x is None else x for x in a] for a in t.distances])
            assert np.array_equal(z,Y) and h==t.H and np.array_equal(z[-1],dijkstra(g))
            bits2=np.zeros_like(bits)
            pos=[{int(x):1<<i for i,x in enumerate(ns) if x>=0} for ns in u]
            for i,step in enumerate(t.parents):
                for j,P in enumerate(step):
                    if P:bits2[i,j]=sum(pos[j][a] for a in P)
            assert np.array_equal(bits,bits2)
            if name.startswith('width') or name=='joint32':assert len(g.incoming[s])==4
            if name.startswith('depth'):assert h==int(name[5:]) and b==0
            if name.startswith('degree'):
                a=int(name[6:]);assert np.all((w>0).sum(1)>=a) and w.shape[1]<=a+2
            if name.startswith('sparse'):assert h>=4 and z[-1].min()>=0
            assert int(z.max())==int(r['dmax'])
            tot+=n-1;elig+=(z[1:]>=0).sum()-h;maximum=max(maximum,int(z.max()))
            novel+=int((z>=134).any());over+=int((z>=144).any());revs+=int((z[1:]<z[:-1]).sum())
    stats={k:round(st.mean(float(r[k]) for r in rows),5) for k in ['n','H','degree','revs','revised','wait','near','gap','tie']}
    return name,marks,dict(split=name,graphs=len(rows),nodes=tot,updates=elig,revcount=revs,max_d=maximum,n_above133=novel,n_above143=over,**stats)
def check_pairs(a,b,shift):
    with np.load(ROOT/'bank'/(a+'.npz')) as u,np.load(ROOT/'bank'/(b+'.npz')) as v:
        assert set(u.files)==set(v.files)
        for key in u:
            if not key.startswith('u'):continue
            w='w'+key[1:];z='z'+key[1:]
            if shift:
                assert np.array_equal(u[key],v[key]) and np.array_equal(u[w],v[w])
                assert np.array_equal(v[z],np.where(u[z]<0,-1,u[z]-u[z][0].max()))
            else:
                def edges(t):
                    return {(int(t[key][i,j]),i,int(t[w][i,j])) for i,j in zip(*(t[w]>0).nonzero())}
                assert edges(u)<edges(v) and np.array_equal(u[z][0],v[z][0])
def main():
    old=ROOT.parent/'cross-round-information-contract/tmp/plan014-stage1-wide-cache'
    if not old.exists():old=Path('tmp/plan014-stage1-wide-cache')
    reg=set()
    for f in sorted(old.glob('*.npz')):
        with np.load(f) as data:
            U,W=data['neighbors'],data['weights']
            if f.stem=='train':assert np.array_equal(np.unique(data['distance']),np.arange(-1,134))
            for o,_,n,s,*_ in data['index'].astype(int):reg.add(signature(U[o:o+n],W[o:o+n],s))
    assert len(reg)>=23500
    with ProcessPoolExecutor(6) as pool:Z=list(pool.map(verify,[f.stem for f in sorted((ROOT/'bank').glob('*.csv'))]))
    seen=set();tbl={a:set(b) for a,b,c in Z}
    for a,b,c in Z:
        assert len(b)==len(set(b)) and not set(b)&reg
        if a in ['idb0','sparse512b0','competition']:continue
        assert not (seen&set(b));seen.update(b)
    assert tbl['high']|tbl['low']<=tbl['competition'] and not tbl['high']&tbl['low']
    for a in ('id','sparse512'):check_pairs(a,a+'b0',True)
    for a in ('degree6','degree10'):check_pairs('sparse128',a,False)
    with (ROOT/'bank_stats.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(Z[0][2]));w.writeheader();w.writerows(c for a,b,c in Z)
    print('old_unique',len(reg),'new_unique_evaluated',len(seen),'all_rows',sum(len(b) for a,b,c in Z))
    print('manifest',hashlib.sha256(''.join(sha(f) for f in sorted((ROOT/'bank').glob('*'))).encode()).hexdigest())
if __name__=='__main__':main()
