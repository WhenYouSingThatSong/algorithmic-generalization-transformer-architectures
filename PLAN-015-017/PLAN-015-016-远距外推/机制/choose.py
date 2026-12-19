from far import *
import hashlib
def order(*key):return hashlib.blake2b(str(key).encode(),digest_size=8).hexdigest()
entries=[];counts=[];events=[]
for k in focal:
    G=graphs_far(k)
    for sd in seeds:
        a,b=focus(k);A=history(k,a,sd,G);B=history(k,b,sd,G)
        bins=defaultdict(list)
        for e in G:
            g=e.seed;L=horizon(k,e);x=A[g][:L+1];z=B[g][:L+1]
            y=e.distance[np.minimum(np.arange(L+1),e.depth)]
            ok=x==y;ok2=z==y
            for v in range(len(e.neighbors)):
                if v==e.source:continue
                r=int((y[:,v]>=0).argmax());anc=int((y[:,v]==y[-1,v]).argmax())
                for phase,lo,hi in ([('early',r,anc),('late',anc,e.depth)] if k=='depth32' else [('sparse',anc,L)]):
                    if k=='depth32':
                        if ok[lo,v] or ok2[lo,v]:continue
                        diff=np.flatnonzero((ok^ok2)[lo+1:hi+1,v])
                        t=lo+int(diff[0]) if len(diff) else hi-1
                        win=('D1' if ok[t+1,v] else 'D3') if len(diff) else ('no_split' if hi>lo else 'no_step')
                        tag=phase+('_same_' if x[lo,v]==z[lo,v] else '_different_')+win
                    else:
                        if not(ok[lo,v] and ok2[lo,v]):continue
                        diff=np.flatnonzero(~(ok&ok2)[lo+1:hi+1,v])
                        t=lo+int(diff[0]) if len(diff) else hi-1
                        win='keep' if not len(diff) else 'D2_bad' if ok[t+1,v] else 'C_bad' if ok2[t+1,v] else 'both_bad'
                        I=e.neighbors[v][e.weights[v]>0].astype(int)
                        tag=('clean_' if (ok[t,I]&ok2[t,I]).all() else 'other_')+win
                    past=int((ok[lo:t+1,v]&ok2[lo:t+1,v]).any())
                    d=dict(task=k,seed=sd,g=g,v=v,t=t,initial=lo,end=hi,section='s3' if k=='depth32' else 's4',
                        group=tag,period=phase,side=win,both_before=past,owner='pair' if k=='depth32' else 'all')
                    events.append(d)
                    bins[tag].append(d)
        for tag,r in bins.items():
            seen=set();n=0
            for d in sorted(r,key=lambda row:order(tag,sd,row['g'],row['v'])):
                if n>=4 or d['side']=='no_step':break
                if d['g'] in seen:continue
                seen.add(d['g']);entries.append(dict(sid=len(entries),**d));n+=1
            counts.append(dict(task=k,seed=sd,group=tag,total=len(r),graphs=len(set(d['g'] for d in r)),both_before=sum(d['both_before'] for d in r),picked=n))
save('sites.csv',entries);save('counts.csv',counts);save('events.csv',events)
print(len(events),len(entries))
