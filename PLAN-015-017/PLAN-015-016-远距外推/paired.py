"""Natural events on complete graphs. No intervention-based or learned selection."""
from measure import *
from collections import defaultdict
@lru_cache(None)
def arrays(name):
    with np.load(ROOT/'bank'/(name+'.npz')) as r:return {k:r[k] for k in r if k[0] in 'uw'}
def order(a,b,y,t0,t1,base):
    live=(a[t0,base]!=y[t0,base])&(b[t0,base]!=y[t0,base])&(t0<t1)
    same=a[t0,base]==b[t0,base]
    step=np.arange(y.shape[0])[:,None]
    def when(x):
        return np.where((x==y)&(step>=t0)&(step<=t1),step,999).min(0)
    A=when(a);B=when(b)
    z=Counter()
    for prefix,mask in [('any_',live),('same_',live&same)]:
        z[prefix+'start']=int(mask.sum())
        for k,c in [('D1',A<B),('D3',A>B),('both',(A==B)&(B<999)),('neither',(A==B)&(B==999))]:
            z[prefix+k]=int((mask&c).sum())
        assert z[prefix+'start']==sum(z[prefix+k] for k in ['D1','D3','both','neither'])
        for tag,x,whenx,other in [('D1',a,A,B),('D3',b,B,A)]:
            v=base[mask&(whenx<other)]
            t=whenx[v]
            z[prefix+tag+'_unchanged']=int((x[t,v]==x[t-1,v]).sum())
    return z
def paired(seed):
    out=[]
    for name in ['depth20','depth32','depth48','depth52','depth64','joint32','sparse','sparse64','sparse128','sparse256','sparse512','sparse512b0','degree6','degree10']:
        deep=name.startswith(('depth','joint'))
        x,y=('D1','D3') if deep else ('C','D2')
        tag=defaultdict(Counter)
        def read(a):return np.load(ROOT/'traces'/f'{a}_{seed}'/(name+'.npz'))
        with read(x) as A,read(y) as B:
            for k,s,h,b,v,z,gap,ext in refs(name):
                a=A[k][:h+12];d=B[k][:h+12]
                base=np.arange(z.shape[1]);anchor=(z==z[-1]).argmax(0)
                if deep:
                    start=(z>=0).argmax(0)
                    for period,l,r in [('early',start,anchor),('late',anchor,np.full_like(anchor,h-1))]:
                        tag[period].update(order(a[:h,v],d[:h,v],z,l,r,base))
                else:
                    p=a[:,v];q=d[:,v];end=z[-1]
                    live=(p[anchor,base]==end)&(q[anchor,base]==end)
                    step=np.arange(len(p))[:,None]
                    def onset(x):return np.where((step>anchor)&(x!=end),step,999).min(0)
                    i=onset(p);j=onset(q)
                    t=np.minimum(i,j);mask=live&(t<999)
                    u=arrays(name)['u'+k][v];w=arrays(name)['w'+k][v]
                    clean=np.zeros(len(live),bool)
                    r=base[mask];parent=u[r];T=t[r]-1
                    Y=np.insert(z,s,b,axis=1)
                    actual=Y[np.minimum(h-1,T)[:,None],parent]
                    def before(model):return model[T[:,None],parent]
                    clean[r]=(((before(a)==actual)&(before(d)==actual))|(w[r]==0)).all(1)
                    tag['stable'].update(dict(both_start=int(live.sum()),C=int((live&(i<j)).sum()),
                         D2=int((live&(j<i)).sum()),together=int((mask&(i==j)).sum()),keep=int((live&(t==999)).sum()),
                         clean_C=int((clean&(i<j)).sum()),clean_D2=int((clean&(j<i)).sum()),clean_both=int((clean&(i==j)).sum())))
        for duration,c in tag.items():
            if not deep:assert c['both_start']==sum(c[i] for i in ['C','D2','together','keep'])
            out.append(dict(seed=seed,split=name,period=duration,**c))
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:rows=[r for t in pool.map(paired,[7,42,1234,2024,2025,2026,7777]) for r in t]
    for name in ['deep','sparse']:
        f=name+'_events.csv';write(f,[r for r in rows if (r['period']=='stable')==(name=='sparse')]);pack(f)
