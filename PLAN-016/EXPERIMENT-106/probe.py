"""Interventions already recorded on first 100 graphs. No new model calls."""
from analyze import *

def decode(raw,s,b):
    z=np.where(raw[...,1],raw[...,0].astype("i2"),-1)
    z[...,s]=b
    return z

def compare(item):
    split,seed=item
    paths=[case(a,split,seed) for a in arms]
    tab=defaultdict(Counter)
    sites=[{(r["graph"],int(r["anchor"])):int(r["node"]) for r in rows(p/"sites.csv")
            if r["mode"]=="fields_h" and int(r["delta"])==-1} for p in paths]
    assert all(z==sites[0] for z in sites)
    with ExitStack() as stack:
        db=[stack.enter_context(np.load(p/"FR.npz")) for p in paths]
        interventions=[stack.enter_context(np.load(p/"interventions.npz")) for p in paths]
        for key,s,h,u,w,d in list(datasets(split))[:100]:
            n=len(u)
            truth=d[-1]
            clean=decode(np.stack([dbi[key] for dbi in db]),s,d[0,s])
            for anchor in (0,50):
                t=h+anchor-1
                base=clean[:,t:t+21]
                ix=np.arange(n)!=s
                def branch(name):
                    raw=np.stack([z[f"{key}_{anchor}_{name}"] for z in interventions])
                    return decode(raw,s,d[0,s])
                assert np.array_equal(branch("identity"),base[:,1:])
                for name in ("fr_tf","truth_fr","truth_tf","zero","hard_distance","shuffle"):
                    pred=branch(name)
                    for step in (1,20):
                        alt=pred[:,step-1]==truth
                        orig=base[:,step]==truth
                        for i,a in enumerate(arms):
                            k=tab["hidden_pair",a,anchor,name,step]
                            k.update(n=count(ix),clean=count(orig[i]&ix),correct=count(alt[i]&ix),
                                     helped=count(alt[i]&~orig[i]&ix),hurt=count(~alt[i]&orig[i]&ix))
                if (key,anchor) not in sites[0]:
                    continue
                node=sites[0][key,anchor]
                valid=u>=0
                child=ix&(u==node).any(1)
                good=base==truth
                for delta in (-1,1):
                    edited=truth.astype(int).copy()
                    edited[node]+=delta
                    alt=np.where(valid,edited[u]+w,10000).min(1)
                    affected=child&(alt!=truth)
                    for kind in ("fields","fields_h","soft"):
                        pred=branch(f"{kind}_{delta}")
                        # soft donor value can differ from its truth. Inspect separately.
                        for l,r in pairs[:5]:
                            use=[l,r]
                            if not good[use,:2,node].all():
                                continue
                            mask=good[use,:2].all((0,1))
                            vis=mask&child
                            critical=mask&affected
                            for i in use:
                                bad=pred[i]!=truth
                                k=tab["pulse",arms[l]+"_"+arms[r],arms[i],anchor,kind,delta]
                                k.update(n=1,edit1=int(not bad[0,node]),edit20=int(not bad[-1,node]),
                                    edit20_base=int(good[i,-1,node]),direct=count(vis),
                                    direct_hurt=count(vis&bad[0]),critical=count(critical),
                                    crit_hurt=count(critical&bad[0]),all_next=count(mask&ix),
                                    elsewhere=count(mask&ix&bad[0]&(np.arange(n)!=node)),
                                    new20=count((np.arange(n)!=node)&ix&bad[-1]&good[i,-1]),
                                    rescue20=count((np.arange(n)!=node)&ix&~bad[-1]&~good[i,-1]))
    result=defaultdict(list)
    for (name,*vals),counter in tab.items():
        labels=("arm","anchor","mode","t") if name=="hidden_pair" else ("pair","arm","anchor","kind","delta")
        result[name].append(dict(split=split,seed=seed,**dict(zip(labels,vals)),**counter))
    return result

if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        result=list(pool.map(compare,[(x,s) for x in ["sparse","depth20"] for s in seeds]))
    save(result,Path(sys.argv[1]))
