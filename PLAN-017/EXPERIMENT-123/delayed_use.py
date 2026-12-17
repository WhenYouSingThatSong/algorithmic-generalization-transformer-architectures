"""Paired mod-23 DAGs for inspecting delayed use. No model or dataset files needed."""
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools"/"c_local_update"))
from rebinding import render

DEPTHS = (8,16,32,60)
COUNT = 64


def family(depth, gid):
    """At fixed depth all three problems differ by one reference in u."""
    rng = random.Random(f"p017-delayed-use-v1/{depth}/{gid}")
    names = [f"x_{i}" for i in rng.sample(range(128),128)]
    k = [f"k{i}" for i in range(6)]
    pre = list(zip(k, rng.sample(range(1,23),6)))
    # Two chains and independent, shallow background expressions.
    branches = [[k[0]],[k[3]]]
    order = [0]*(depth-1)+[1]*depth+[2]*(121-2*depth)
    rng.shuffle(order)
    for i,which in enumerate(order):
        dest = f"v{i}"
        if which==2:
            rhs = rng.sample(k, 2)
        else:
            lane = branches[which]
            rhs = [lane[-1],rng.choice([k[2],k[4],k[5]])]
            lane.append(dest)
        rng.shuffle(rhs)
        pre.append((dest,tuple(rhs)))
    assert len(pre)==126
    offset = rng.randrange(2)
    swap = rng.randrange(2)
    variants = {}
    for j in (0,depth//2-1,depth-1):
        pair = [branches[0][j],k[1]]
        last = [branches[1][-1],"u"]
        if offset:
            pair.reverse()
        if swap:
            last.reverse()
        graph = render(pre+[("u",tuple(pair)),("z",tuple(last))], names, True)
        variants[depth-1-j] = graph
    return variants


def verify(graph, depth, wait):
    # Independent pass over rendered symbols, ignoring the graph annotations.
    nodes = graph["nodes"]
    assert len(nodes)==128 and len(graph["tokens"])<=1024
    lookup, row = {}, []
    for token in graph["tokens"]+["<EQ_SEP>"]:
        if token!="<EQ_SEP>":
            row.append(token)
            continue
        dest = row[-1]
        assert dest not in lookup and row[-2]=="="
        if len(row)==3:
            d,v=0,int(row[0])
        else:
            assert len(row)==5 and row[1]=="ADD" and row[0]!=row[2]
            a,b = lookup[row[0]],lookup[row[2]]
            d,v = 1+max(a[0],b[0]),(a[1]+b[1])%23
        entry = nodes[len(lookup)]
        assert (entry["name"],entry["depth"],entry["truth"])==(dest,d,v)
        lookup[dest]=(d,v)
        row=[]
    assert len(lookup)==128 and nodes[-2]["depth"]==depth-wait
    assert nodes[-1]["depth"]==depth+1 and 126 in nodes[-1]["parents"]
    assert max(t[0] for t in lookup.values())+1==depth+2


def audit():
    out=csv.writer(sys.stdout,lineterminator="\n")
    out.writerow(["max_depth","rounds","wait","pairs","same_target_as_fresh","tokens","sha256"])
    seen=set()
    for depth in DEPTHS:
        bins={}
        for gid in range(COUNT):
            graphs=family(depth,gid)
            ref=graphs[0]
            for wait,g in graphs.items():
                verify(g,depth,wait)
                encoded=json.dumps(g["tokens"],separators=(",",":")).encode()
                assert encoded not in seen
                seen.add(encoded)
                diffs=[i for i,(a,b) in enumerate(zip(g["tokens"],ref["tokens"],strict=True)) if a!=b]
                assert len(diffs)==int(wait>0)
                if wait:
                    assert g["nodes"][-3]["pos"]<diffs[0]<g["nodes"][-2]["pos"]
                assert g["nodes"][-1]["pos"]==ref["nodes"][-1]["pos"]
                h,values=bins.setdefault(wait,(hashlib.sha256(),[]))
                h.update(encoded)
                values.append(g["nodes"][-1]["truth"]==ref["nodes"][-1]["truth"])
        for wait,(h,values) in sorted(bins.items()):
            out.writerow([depth+1,depth+2,wait,len(values),sum(values),len(ref["tokens"]),h.hexdigest()])


if __name__=="__main__":
    audit()
