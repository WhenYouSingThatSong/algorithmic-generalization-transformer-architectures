"""Recompute arm and paired-site counts directly from CPU replay traces."""
import csv,hashlib,json,gzip,sys
from pathlib import Path
from collections import defaultdict


def review(folder, old):
    meta=json.loads((folder/"verified.json").read_text())
    for path,sha in meta.items():
        assert hashlib.sha256((folder/path).read_bytes()).hexdigest()==sha
    assert not list(csv.DictReader((folder/"diff.csv").open()))
    source={}
    for seed in (17,18,19):
        with gzip.open(old/f"{seed}-paired.jsonl.gz","rt") as f:
            for line in f:
                r=json.loads(line)
                source[seed,r["n"],r["i"]]=r
    table={}
    for row in csv.DictReader((folder/"summary.csv").open()):
        key=(int(row["seed"]),int(row["n"]),row["arm"],row["group"])
        assert key not in table
        table[key]=row
    assert len(table)==243
    sites=defaultdict(dict)
    with gzip.open(folder/"trace.csv.gz","rt") as raw:
        for row in csv.DictReader(raw):
            seed,n,i,j,y,stable=(int(row[k]) for k in "seed n i donor y stable".split())
            arm,mode=row["arm"],row["mode"]
            a=source[seed,n,i]
            b=source[seed,n,j]
            p=[int(row[k]) for k in "edit p1 p2 p3 p4".split()]
            assert y==a["y"] and b["y"]==p[0] and (mode=="other")==bool(y!=p[0])
            assert (mode=="self")==bool(i==j)
            if mode=="self":
                assert p==a["pred"][arm]
            else:
                assert a["tokens"]!=b["tokens"]
            assert all(t["pred"][m][0]==t["y"] for m in ("normal","hold") for t in (a,b))
            assert stable==all(a["pred"][m]==[y]*5 for m in ("normal","hold"))
            group=sites[seed,n,arm,mode]
            assert i not in group
            group[i]=(j,stable,y,p)
    assert len(sites)==54
    out=csv.writer(sys.stdout,lineterminator="\n")
    out.writerow(["seed","n","arm","count","stable","site_hash","other_ever","other_last","other_fixed","stable_ever","stable_last","stable_fixed"])
    for seed in (17,18,19):
        for n in (12,32,36):
            hashes=set()
            for arm in ("normal","hold"):
                same,other=[sites[seed,n,arm,k] for k in ("same","other")]
                spec=[(i,same[i][0],other[i][0]) for i in sorted(other)]
                digest=hashlib.sha256(json.dumps(spec).encode()).hexdigest()
                hashes.add(digest)
                for mode in ("self","same","other"):
                    group=sites[seed,n,arm,mode]
                    assert group.keys()==other.keys()
                    for sub in ("eligible","stable_eligible"):
                        sel=[v for v in group.values() if sub=="eligible" or v[1]]
                        obs=[len(sel)]+[sum(bool(fn(y,p)) for j,t,y,p in sel) for fn in (
                            lambda y,p:p[1]==y,lambda y,p:p[-1]==y,lambda y,p:p[-2:]==[y]*2,
                            lambda y,p:p[1:]==[y]*4,lambda y,p:p[-1]==p[0])]
                        a=table[seed,n,arm,sub+"_"+mode]
                        assert obs==[int(a[k]) for k in "count next end last2 all4 donor_end".split()]
                both=list(other.values())
                fixed=[v for v in both if v[1]]
                out.writerow([seed,n,arm,len(both),len(fixed),digest]+[sum(bool(fn(y,p)) for j,t,y,p in rows)
                      for rows in (both,fixed) for fn in (lambda y,p:y in p[1:],lambda y,p:y==p[-1],lambda y,p:len(set(p))==1)])
            assert len(hashes)==1


if __name__=="__main__":
    review(Path(sys.argv[1]),Path(sys.argv[2]))
