"""Fresh graph bank for frozen tests. No model weights read here."""
from pathlib import Path
import hashlib, random, json, inspect, sys, csv
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parent
for p in (Path('PLAN-014'),ROOT.parent/'cross-round-information-contract/PLAN-014'):
    if p.exists():sys.path.insert(0,str(p));break
import graph_data as gd
from simulator import Graph,dijkstra
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(Path(gd.__file__))=='1805839a3b13d96ce4b8613de22536c22cad0f7d7aeF3748da9899a7f623b369'.lower()
# Keep all of bands-b except first-layer returns for widths >= 12.
src=inspect.getsource(gd._layered)
src=src.replace('direct = width if width <= 4 else width // 2','direct = 4').replace('zip(order[direct:], order[:direct])','zip(order[direct:], order[:-direct])')
ns=dict(vars(gd));exec(src,ns);wide=ns['_layered']
names='id depth20 sparse depth32 depth48 depth64 width12 width16 width24 joint32 sparse64 sparse128 sparse256 sparse512 competition'.split()
def trace(g):
    # Vectorized pure Bellman. Independently verify each persisted row below.
    n=g.n;D=max(5,max(map(len,g.incoming)))
    u=np.full((n,D),-1,np.int16);w=np.zeros((n,D),np.uint8)
    for v,r in enumerate(g.incoming):
        for i,(a,b) in enumerate(r):u[v,i]=a;w[v,i]=b
    assert w.min()>=0 and w.max()<=5 and (w>0).sum()==len(g.edges)
    y=np.full(n,10000,np.int16);y[g.source]=g.base
    cost=np.where(w,w.astype(np.int16),10000);z=[y]
    for t in range(1,n+1):
        c=y[u]+cost
        x=np.minimum(10000,c.min(1));x[g.source]=g.base
        z.append(x)
        if np.array_equal(y,x):break
        y=x
    else:raise ValueError('no fixed point')
    return u,w,np.array(z)
def draw(name,i):
    sid=30_000_000+names.index(name)*100000+i
    rng=random.Random(f'extra1516/v1/{name}/{sid}')
    base=0 if name.startswith(('depth','joint','competition')) else random.Random(f'offset/{sid}').randrange(116)
    deep=name.startswith(('depth','competition','joint'))
    sparse=name.startswith('sparse')
    h=int(name[5:]) if name.startswith('depth') else 20 if name=='competition' else 32 if deep else None
    width=int(name[5:]) if name.startswith('width') else 12 if name=='joint32' else rng.choice((3,4))
    for attempts in range(1,3001):
        if sparse:
            if name=='sparse':g=gd._sparse(rng,base)
            else:
                n=int(name[6:])
                ed=[]
                for v in range(n):
                    for a in rng.sample(range(n-1),rng.choice((3,4))):ed.append((a+(a>=v),v,rng.randint(1,5)))
                g=Graph(n,rng.randrange(n),base,tuple(sorted(ed)))
        else:
            levels=rng.randint(h-1,3*h//2) if deep else rng.randint(5 if width==3 else 4,8)
            g,_=(wide if width>=12 else gd._layered)(rng,levels,width,base,gd.CANDIDATES['bands-b'])
        u,w,z=trace(g);H=len(z)-1
        if z[-1].max()>=10000:continue
        if (deep and H!=h) or (sparse and H<4) or (not deep and not sparse and not 5<=H<=8):continue
        return sid,g,attempts
    raise ValueError((name,i))
def augmented(g,sid,d):
    rng=random.Random(f'augment/{sid}/{d}')
    E=list(g.edges)
    for v,row in enumerate(g.incoming):
        pool=sorted(set(range(g.n))-{v}-{u for u,_ in row})
        for u in rng.sample(pool,rng.randint(d,d+2)-len(row)):E.append((u,v,rng.randint(1,5)))
    return Graph(g.n,g.source,g.base,tuple(sorted(E)))
def audit(sid,g,attempts):
    u,w,z=trace(g);n=g.n;H=len(z)-1
    assert np.array_equal(z[-1],dijkstra(g)) and z[-1].max()<10000
    live=np.arange(n)!=g.source
    assert np.all(z[1:]<=z[:-1]) and (z[1:-1]!=z[:-2]).any(1).all()
    # Edge-list reduction with self-retention vs incoming-only recurrence
    a,v,b=np.array(g.edges).T
    p=z[:-1].copy()
    np.minimum.at(p.T,v,(z[:-1,a]+b).T)
    assert np.array_equal(p,z[1:])
    c=z[:-1,u]+np.where(w,w.astype(np.int16),10000)
    mask=(c==z[1:,:,None])&(w>0)&(z[1:,:,None]<10000)&live[:,None]
    bits=np.zeros(z.shape,np.int32)
    bits[1:]=(mask*(1<<np.arange(w.shape[1]))).sum(-1)
    assert np.array_equal(bits>0,(z<10000)&live)
    rev=((z[1:]<z[:-1])&(z[:-1]<10000)).sum(0)[live]
    final=np.sort(c[-1,live])[:,:2];gap=final[:,1]-final[:,0]
    first=(z<10000).argmax(0);anchor=(z==z[-1]).argmax(0)
    z[z>=10000]=-1
    row=dict(seed=sid,n=n,source=g.source,b=g.base,H=H,tries=attempts,dmax=int(z.max()),endmax=int(z[-1].max()),degree=len(a)/n,
        srcdeg=len(g.incoming[g.source]),maxdeg=int((w>0).sum(1).max()),revised=(rev>0).mean(),revs=rev.mean(),
        wait=(anchor-first)[live].mean(),tie=(gap==0).mean(),gap=gap.mean(),near=(gap<=1).mean(),score=rev.mean()+(gap<=1).mean(),
        out_of_vocab=int((z>=144).sum()),not_trained=int(((z>=134)&(z<144)).sum()),topology=hashlib.sha256(repr((g.source,g.edges)).encode()).hexdigest())
    return row,(u,w,z,bits)
def dump(name,items):
    rows=[];arrays={}
    for row,(u,w,z,bits) in items:
        rows.append(row)
        for key,val in zip('uwzp',(u,w,z,bits)):arrays[key+str(row['seed'])]=val
    with (ROOT/'bank'/f'{name}.npz').open('xb') as f:np.savez_compressed(f,**arrays)
    with (ROOT/'bank'/f'{name}.csv').open('x',newline='') as f:
        d=csv.DictWriter(f,fieldnames=list(rows[0]));d.writeheader();d.writerows(rows)
def build(name):
    count=128 if name=='competition' else 64 if name in ('id','depth20','sparse','depth32','sparse128') else 32
    raw=[draw(name,i) for i in range(count)]
    items=[audit(*e) for e in raw]
    if name=='competition':
        items.sort(key=lambda r:r[0]['score'])
        dump('low',items[:32]);dump('high',items[-32:])
    if name in ('id','sparse512'):
        dump(name+'b0',[audit(s,Graph(g.n,g.source,0,g.edges),a) for s,g,a in raw])
    if name=='sparse128':
        for d in (6,10):dump('degree'+str(d),[audit(s,augmented(g,s,d),a) for s,g,a in raw])
    dump(name,items)
    print(name,len(items),max(r['dmax'] for r,_ in items),flush=True)
def readset(name,all_graphs=False):
    from stage1_data import Example
    with (ROOT/'bank'/f'{name}.csv').open() as f:rows=list(csv.DictReader(f))
    out=[]
    with np.load(ROOT/'bank'/f'{name}.npz') as pack:
        for r in rows:
            if not all_graphs and int(r['out_of_vocab']):continue
            u,w,z,bits=[pack[k+r['seed']] for k in 'uwzp']
            out.append(Example(int(r['seed']),int(r['source']),int(r['b']),int(r['H']),float(r['revised']),float(r['tie']),u,w,z,bits))
    return out
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    (ROOT/'bank').mkdir(exist_ok=True)
    assert not list((ROOT/'bank').iterdir())
    with ProcessPoolExecutor(10) as pool:list(pool.map(build,names))
