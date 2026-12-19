"""Choose episodes from archived natural trajectories, before frozen intervention."""
from shared import *
import gzip
selections=[];counts=[]
def rank(*keys):return hashlib.blake2b(str(keys).encode(),digest_size=8).hexdigest()
def select(k,sd,section,a,groups,cap):
    for tag,items in groups.items():
        pergraph=defaultdict(list)
        for gid,v,t,initial,end in items:pergraph[int(gid)].append((int(v),int(t),int(initial),int(end)))
        ordered=sorted(pergraph,key=lambda i:rank(sd,k,section,a,tag,i))
        counts.append(dict(task=k,seed=sd,section=section,owner=a,group=tag,events=len(items),graphs=len(ordered),chosen=min(len(ordered),cap)))
        for g in ordered[:cap]:
            v,t,start,end=min(pergraph[g],key=lambda e:rank(g,*e,sd,tag))
            selections.append(dict(sid=len(selections),task=k,seed=sd,section=section,owner=a,group=tag,g=g,v=v,t=t,initial=start,end=end))
def runselect(k,G,sd,wr):
    log={a:history(k,a,sd,G) for a in arms}
    s2={a:defaultdict(list) for a in arms};s3=defaultdict(list);s4=defaultdict(list)
    for e in G:
        g=e.seed;H=e.depth;L=stop(e,k)
        y=e.distance[np.minimum(np.arange(L+1),H)]
        n=len(e.neighbors);live=np.arange(n)!=e.source
        p={a:log[a][g][:L+1] for a in arms}
        ok={a:z==y for a,z in p.items()}
        for a in arms:
            for late in [0,1]:
                rounds=np.arange(1,L)[:,None]
                valid=(y[1:-1]>=0)&live&((rounds>(10 if k=='depth20' else H))==late)
                b=ok[a][1:-1];c=ok[a][2:]
                for cat,mask in [('wrong',~b),('break',b&~c),('down',b&c&(y[2:]<y[1:-1])),('keep',b&c&(y[2:]==y[1:-1]))]:
                    key=('late_' if late else 'early_')+cat
                    x=s2[a][key];ti,v=np.nonzero(valid&mask)
                    x.extend(zip([g]*len(v),v,ti+1,ti+1,ti+2))
        if k=='test_id':continue
        reach=(y>=0).argmax(0);anchor=(y==y[-1]).argmax(0)
        for v in np.where(live)[0]:
            r=int(reach[v]);b=int(anchor[v]);assert 1<=r<=b<H+1
            if k=='depth20':
                for sec,start,end in [('early',r,b),('late',b,H)]:
                    if ok['D1'][start,v] or ok['D3'][start,v]:continue
                    match='same' if p['D1'][start,v]==p['D3'][start,v] else 'different'
                    diff=np.where((ok['D1'][:,v]^ok['D3'][:,v])[start+1:end+1])[0]
                    t=start+int(diff[0]) if len(diff) else end-1
                    cat=('D3' if ok['D3'][t+1,v] else 'D1') if len(diff) else 'neither' if end==start else 'no_split'
                    key=sec+'_'+match+'_'+cat
                    wr.writerow([g,sd,v,sec,start,end,key,t if end>start else -1,p['D1'][start,v],p['D3'][start,v],p['D1'][end,v],p['D3'][end,v],y[start,v],y[end,v]])
                    if end>start:s3[key].append((g,v,t,start,end))
            elif ok['C'][b,v] and ok['D2'][b,v]:
                bad=np.where(~(ok['C'][:,v]&ok['D2'][:,v])[b+1:L+1])[0]
                t=b+int(bad[0]) if len(bad) else L-1
                cat='keep' if not len(bad) else 'D2_bad' if ok['C'][t+1,v] else 'C_bad' if ok['D2'][t+1,v] else 'both_bad'
                parents=e.neighbors[v][e.weights[v]>0].astype(int)
                clean=all(ok[a][t,parents].all() for a in ['C','D2'])
                key=('clean_' if clean else 'other_')+cat
                s4[key].append((g,v,t,b,L))
    for a in arms:select(k,sd,'s2',a,s2[a],12)
    select(k,sd,'s3','pair',s3,16);select(k,sd,'s4','all',s4,16)
with gzip.open(out/'D13_all.csv.gz','xt',newline='') as f:
    wr=csv.writer(f);wr.writerow('g seed v period start end group t D1start D3start D1end D3end ystart yend'.split())
    for k in tasks:
        G=pool(k)
        for sd in seeds:
            runselect(k,G,sd,wr)
            print(k,sd,len(selections),flush=True)
save('counts.csv',counts);save('sites.csv',selections)
