"""Independent accounting from raw probe, intervention and pair exports."""
from summarize import *
from simulator import clean_trace,step
def obs():
    k0='机制/'
    raw=readfile(k0+'pre01/pool.csv'); assert len(raw)==192
    valid=Counter();sites={};hist=[]
    for name in set(r['task'] for r in raw):
        with np.load(ROOT/'bank'/(name+'.npz')) as d:
            for r in [q for q in raw if q['task']==name]:
                i=int(r['idx']);k=r['g'];s,h,b=map(int,(refs(name)[i][1:4]));assert refs(name)[i][0]==k
                u,w,z=d['u'+k],d['w'+k],d['z'+k]
                assert (int(r['n']),int(r['H']),int(r['b']))==(len(w),h,b)
                valid[name,i]=int((z[1:]>=0).sum()-h+(len(u)-1)*(4 if name.startswith('depth') else 12))
                if int(r['paired']):
                    F,V,U,delta=[int(r[c]) for c in ['fr','v','u','delta']]
                    assert w[U][u[U]==F].item()==int(r['orig'])
                    def graph(a):return Graph(len(u),s,b,tuple((int(u[v,j]),int(v),int(w[v,j])+(a if v==U and u[v,j]==F else 0)) for v,j in zip(*(w>0).nonzero())))
                    gg=[graph(a) for a in (0,delta)]
                    Y=[dijkstra(g) for g in gg];assert tuple(z[-1])==Y[0]
                    assert Y[0][V]+delta==Y[1][V] and Y[0][U]+delta==Y[1][U]
                    assert max(d for a in clean_trace(gg[1]).distances for d in a if d is not None)<144
                    for left in (0,1):
                        x=list(Y[left]);x[U]=Y[1-left][U]
                        pair=[step(g,step(g,x,'bellman'),'bellman')[V] for g in gg]
                        sites[k,str(left)]=Y[left][V],Y[1-left][V]
                        hist.append((name,pair==[y[V] for y in Y]))
    print('counterfactual sites and exact two step',Counter(hist))
    probe=readfile(k0+'tables01/ap.csv');x=defaultdict(dict)
    for r in probe:
        name=r['test'];f=int(r['fold'])
        if r['label']=='error':
            assert int(r['n'])==sum(v for (n,i),v in valid.items() if name==n and (f==-1 or (i%4==f)))
            assert int(r['train'])==sum(v for (n,i),v in valid.items() if r['src']==n and (f==-1 or (i%4!=f)))
        if r['sub']=='all' and f==-1:
            x[r['src'],name,r['label'],r['arm'],r['seed']][r['kind']]=r
    inc=defaultdict(list)
    for a,B in x.items():
        u,v=B['fields'],B['both']
        assert u['n']==v['n'] and u['pos']==v['pos']
        if v['ap'] and u['ap']:inc[a[:-1]].append(float(v['ap'])-float(u['ap']))
    for a,d in sorted(inc.items()):
        if a[2]=='error':print(*a,round(median(d),4),sum(v>0 for v in d),len(d))
    M=defaultdict(dict)
    for r in readfile(k0+'tables01/pair.csv'):
        assert tuple(int(r[x]) for x in ['old','new'])==sites[r['gid'],r['left']]
        ok=r['eligible']=='1' and r['normal']==r['old'] and r['normal2']==r['new']
        M[r['task'],r['gid'],r['seed'],r['left']][r['arm']]=[ok]+[r['hold'+i]==r['old'] and r['fix'+i]==r['new'] for i in ['','2']]
    assert len(M)==448 and all(len(e)==4 for e in M.values())
    for name in ('depth32','sparse128'):
        keys=[k for k,v in M.items() if k[0]==name and all(x[0] for x in v.values())]
        print(name,'joint',len(keys),'graphs',len({k[1] for k in keys}),{a:[sum(M[k][a][i] for k in keys) for i in [1,2]] for a in ['C','D1','D2','D3']})
if __name__=='__main__':obs()
