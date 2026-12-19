import sys,gzip,csv
from collections import defaultdict,Counter
from pathlib import Path

p=Path(sys.argv[1])
rows=defaultdict(dict)
with gzip.open(p/"trace.csv.gz","rt") as f:
    for r in csv.DictReader(f):
        if r["mode"]!="other" or r["stable"]!="1":
            continue
        seed,n,i=[int(r[v]) for v in ("seed","n","i")]
        rows[seed,n,i][r["arm"]]=[int(r[f"p{k}"])==int(r["y"]) for k in range(1,5)]
tab=defaultdict(Counter)
for (s,n,i),a in rows.items():
    u,v=a["normal"],a["hold"]
    c=tab[n,s]
    c["total"]+=1
    c["miss"]+=not any(u+v)
    c["nonly"]+=any(u) and not any(v)
    c["honly"]+=any(v) and not any(u)
    if any(u) and any(v):
        c["both"]+=1
        c["nend"]+=u[-1]
        c["hend"]+=v[-1]
        if u.index(True)==v.index(True):
            c["equal"]+=1
            c["neq"]+=u[-1]
            c["heq"]+=v[-1]
        if u.index(True)==v.index(True)<3:
            c["early"]+=1
            c["nearly"]+=u[-1]
            c["hearly"]+=v[-1]
keys="total miss nonly honly both nend hend equal neq heq early nearly hearly".split()
o=csv.writer(sys.stdout,lineterminator="\n")
o.writerow(["n","seed"]+keys)
for k,c in sorted(tab.items()):
    assert c["total"]==sum(c[z] for z in ("miss","nonly","honly","both"))
    o.writerow([*k]+[c[v] for v in keys])
