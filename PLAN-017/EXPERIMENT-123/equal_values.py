"""Conditional diagnostic only. Hold all 128 gold values fixed across a triple."""
import csv,hashlib,json,random,sys
from delayed_use import family,verify,DEPTHS,COUNT,render


def matched(depth,gid):
    rng=random.Random(f"p017-equal/{depth}/{gid}")
    for attempt in range(1,1001):
        trio=family(depth,("equal",gid,attempt))
        nodes=trio[0]["nodes"]
        names=[v["name"] for v in nodes]
        # Solve two homogeneous equations for leaf values 2,4,5 over F_23.
        weights=[]
        for i,v in enumerate(nodes[:-2]):
            if i<6:
                weights.append([int(i==k) for k in (2,4,5)])
            else:
                u,w=v["parents"]
                weights.append([(x+y)%23 for x,y in zip(weights[u],weights[w])])
        parents=[next(k for k in g["nodes"][-2]["parents"] if k!=1) for g in trio.values()]
        assert parents[0]==0
        a,b=[weights[p] for p in parents[1:]]
        scale=rng.randrange(1,23)
        v=[scale*(a[i-2]*b[i-1]-a[i-1]*b[i-2])%23 for i in range(3)]
        if 0 in v or len(set(v))<3:
            continue
        c=rng.sample([z for z in range(1,23) if z not in v],3)
        leaves=[c[0],c[1],v[0],c[2],v[1],v[2]]
        result={}
        for wait,g in trio.items():
            ops=[(i,leaves[i] if i<6 else tuple(row["parents"])) for i,row in enumerate(g["nodes"])]
            result[wait]=render(ops,names,True)
        return result,attempt
    raise RuntimeError((depth,gid))


def audit():
    out=csv.writer(sys.stdout,lineterminator="\n")
    out.writerow(["rounds","triples","inputs","max_draws","distinct_z","sha256"])
    seen=set()
    for depth in DEPTHS:
        h=hashlib.sha256()
        draws,targets=[],set()
        for gid in range(COUNT):
            trio,t=matched(depth,gid)
            draws.append(t)
            ref=trio[0]
            targets.add(ref["nodes"][-1]["truth"])
            for w,g in trio.items():
                verify(g,depth,w)
                assert all((x["truth"],x["name"],x["pos"])==(y["truth"],y["name"],y["pos"])
                           for x,y in zip(ref["nodes"],g["nodes"],strict=True))
                diffs=[i for i,(a,b) in enumerate(zip(ref["tokens"],g["tokens"],strict=True)) if a!=b]
                assert len(diffs)==int(w>0)
                if w:
                    assert g["nodes"][-3]["pos"]<diffs[0]<g["nodes"][-2]["pos"]
                encoded=json.dumps(g["tokens"],separators=(",",":")).encode()
                assert encoded not in seen
                seen.add(encoded)
                h.update(encoded)
        out.writerow([depth+2,COUNT,3*COUNT,max(draws),len(targets),h.hexdigest()])


if __name__=="__main__":
    audit()
