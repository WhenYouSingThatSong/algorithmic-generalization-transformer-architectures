"""Compare intended updates when both networks had correct discrete local inputs."""
from analyze import *

def compare(item):
    split,seed=item
    tab=defaultdict(Counter)
    with ExitStack() as stack:
        db=[stack.enter_context(np.load(case(a,split,seed)/"FR.npz")) for a in arms]
        for key,s,h,u,w,d in datasets(split):
            z=np.stack([f[key][:h] for f in db])
            y=np.where(z[...,1],z[...,0].astype(int),-1)
            y[:,:,s]=d[0,s]
            prev=np.concatenate([np.broadcast_to(d[:1],(6,1,len(u))),y[:,:-1]],1)
            bad=prev!=d[:-1]
            for _ in range(2):
                bad=bad|np.any(bad[:,:,u]&(u>=0),axis=-1)
            old,truth=d[:-1],d[1:]
            revise=(old>=0)&(old>truth)
            steady=(old==truth)&(truth==d[-1])
            steady[:,s]=False
            for l,r in pairs[:3]:
                eligible=~(bad[l]|bad[r])
                for state,mask in (("revise",revise),("minus1",revise&(old-truth==1)),
                                   ("settled",steady),("new",(old<0)&(truth>=0))):
                    m=mask&eligible
                    k=tab[arms[l]+"_"+arms[r],state]
                    k.update(n=count(m),total=count(mask))
                    for i,prefix in ((l,"l"),(r,"r")):
                        unchanged=m&(y[i]==old)
                        k.update({prefix+"_ok":count(m&(y[i]==truth)),
                                  prefix+"_held":count(unchanged),
                                  prefix+"_late":count(unchanged[:-1]&(truth[1:]==truth[:-1])&(y[i,1:]==truth[:-1])),
                                  prefix+"_late_n":count(unchanged[:-1]&(truth[1:]==truth[:-1]))})
    return {"local":[dict(split=split,seed=seed,pair=p,state=st,**k) for (p,st),k in tab.items()]}

if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        result=list(pool.map(compare,[(x,s) for x in ("sparse","depth20") for s in seeds]))
    save(result,Path(sys.argv[1]))
