"""Accounting only; numpy, no model calls. Raw trajectories include the source."""
from bench import *
import lzma,base64
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
def write(name,rows):
    with (ROOT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
@lru_cache(None)
def refs(name):
    Q=[]
    with (ROOT/'bank'/(name+'.csv')).open() as f:rows=list(csv.DictReader(f))
    with np.load(ROOT/'bank'/(name+'.npz')) as d:
        for j,r in enumerate(rows):
            k=r['seed'];s=int(r['source']);h=int(r['H']);b=int(r['b'])
            z=d['z'+k];v=np.arange(z.shape[1])!=s
            u=d['u'+k];w=d['w'+k]
            cost=z[-1,u]+np.where(w,w.astype(np.int32),9999)
            C=np.sort(cost[v],axis=1)
            assert np.array_equal(z[-1,v],C[:,0])
            Q.append((k,s,h,b,v,z[1:,v],C[:,1]-C[:,0],100 if j<8 else 12))
    return Q
def calc(L,y):
    k,s,h,b,v,z,gap,ext=L
    assert y.shape==(h+ext,len(v)) and y.min()>=-1 and y.max()<144 and np.all(y[:,s]==b)
    y=y[:,v];n=len(gap);x=y[:h]
    ok=x==z;live=z>=0;current=np.arange(n)
    first=live.argmax(0);anchor=(z==z[-1]).argmax(0)
    assert (anchor<=h-2).all() and live[-1].all()
    start=ok[anchor,current];end=ok[-1]
    keep=y[h-1:]==z[-1]
    has_lost=(~keep[:13]).any(0)&end
    has_back=keep[:13].any(0)&~end
    recurred=(~keep[:13]&np.maximum.accumulate(keep[:13],axis=0)).any(0)&~end
    hold_all=~(~keep[:13]).any(0)
    held=ok[1:]&ok[:-1]&(z[1:]==z[:-1])&live[1:]
    revised=(z[1:]<z[:-1])&live[:-1]
    correct=y==np.concatenate([z,np.broadcast_to(z[-1],(ext,n))])
    post=correct[:h+12] & (np.arange(h+12)[:,None]>=anchor)
    everlost=((~correct[:h+12])&(np.arange(h+12)[:,None]>=anchor)).any(0)
    item=dict(graphs=1,n=n,dec=live.sum(),hit=(ok&live).sum(),miss=((x<0)&live).sum(),ghost=((x>=0)&~live).sum(),
        unseen=(z>=134).sum(),oov=(z>=144).sum(),first=ok[first,current].sum(),anchor=start.sum(),H=end.sum(),H1=keep[1].sum(),H5=keep[5].sum(),H12=keep[12].sum(),
        lose_to_H=(start&~end).sum(),gain_to_H=(~start&end).sum(),start_break=(everlost&start).sum(),
        lost=(end&~keep[12]).sum(),gained=(~end&keep[12]).sum(),everlost=has_lost.sum(),everback=has_back.sum(),relapse=recurred.sum(),
        steady=hold_all.sum(),rev=revised.sum(),revok=(ok[1:]&revised).sum(),pre_hold=(live[1:]&(z[1:]==z[:-1])&ok[:-1]).sum(),kept=held.sum())
    for j,G in enumerate((gap==0,gap==1,gap>=2)):
        item['gap'+str(j)]=G.sum();item['gapok'+str(j)]=(G&end).sum()
    assert item['H']==item['anchor']-item['lose_to_H']+item['gain_to_H']
    assert item['H12']==item['H']-item['lost']+item['gained']
    assert item['steady']+item['everlost']==item['H']
    assert item['everback']-item['relapse']>=0
    if ext==100:
        item.update(long_n=n,long_H=end.sum(),long_H12=keep[12].sum(),long_H50=keep[50].sum(),long_H100=keep[100].sum())
    return Counter({k:int(t) for k,t in item.items()})
def case(key):
    a,sd=key.split('_');out=[];files=sorted((ROOT/'traces'/key).glob('*.npz'))
    assert len(files)==21
    records=[]
    for f in files:
        groups={'all':Counter()}
        with np.load(f) as d:
            pool=refs(f.stem)
            assert set(d.files)=={r[0] for r in pool}
            for L in pool:
                z=calc(L,d[L[0]]);groups['all'].update(z)
                if f.stem in ('depth52','sparse128','sparse512') and z['unseen']==0:groups.setdefault('seen',Counter()).update(z)
                records.append(dict(split=f.stem,gid=L[0],**z))
        for name,c in groups.items():
            out.append(dict(arm=a,seed=sd,split=f.stem,subset=name,**c))
    write('account/'+key+'.csv',records)
    return out
def pack(n):
    raw=(ROOT/n).read_bytes()
    v=base64.b64encode(lzma.compress(raw)).decode()
    (ROOT/(n+'.b64')).write_text(v)
    print(n,len(v),hashlib.sha256(raw).hexdigest())
if __name__=='__main__':
    (ROOT/'account').mkdir(exist_ok=True)
    codes=sorted(json.loads((ROOT/'verified.json').read_text()))
    assert len(codes)==56
    with ProcessPoolExecutor(8) as pool:rows=[r for sub in pool.map(case,codes) for r in sub]
    write('counts.csv',rows)
    pack('counts.csv');pack('verified.json')
    print('manifest',hashlib.sha256(''.join(sha(f) for f in sorted((ROOT/'bank').glob('*'))).encode()).hexdigest())
