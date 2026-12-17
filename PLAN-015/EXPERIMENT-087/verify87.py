"""Local, offline. python -B verify87.py. A server path argument also checks raw tables."""
import ast
import csv
import hashlib
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
raw = Path(sys.argv[1]) if len(sys.argv) > 1 else None
assert __debug__
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))

scripts = (D/"scripts.txt").read_text().splitlines()
for line in scripts:
    sha, name = line.split()
    p = D/name
    assert digest(p) == sha, name
    ast.parse(p.read_text(encoding="utf8"))
N = 0
for folder in ["graph", "duration", "match", "seq2", "check"]:
    for line in (D/folder/"checksums.txt").read_text().splitlines():
        name, count, sha = line.split()
        p = D/folder/name
        if not p.exists() and name == "sources.csv":
            p = D/("seq2" if folder == "check" else "graph")/name
        if not p.exists():
            assert name in "clean.csv wrong.csv risk.csv fan.csv events.csv lag.csv pairs.csv episodes.csv nulls.csv".split()
            if not raw:
                continue
            p = raw/folder/name
        assert digest(p) == sha and len(rows(p)) == int(count), p
        N += 1

def table(name):
    return rows(D/(name+".csv"))
def get(name, **values):
    hits = [r for r in table(name) if all(r[k]==str(v) for k,v in values.items())]
    assert len(hits)==1, (name,values)
    return hits[0]
for r in table("graph/adoption"):
    assert sum(int(r[k]) for k in r if k.startswith("lag_")) == int(r["N"])
for r in table("graph/impact"):
    if r["exposed"]=="0":
        continue
    key = {k:r[k] for k in ("task","seed","stage")}
    z = get("match/matched", **key)
    assert (r["N"],r["complete"],r["back5"]) == (z["N"],z["full"],z["back"])
    if r["seed"] == "all":
        del key["seed"]
        t = get("duration/history",lag=5,**key)
        assert (t["N"],t["ever"])==(z["full"],z["back"])
        assert get("duration/spread",**key)["edges"] == r["copied"]
for task,n in [("KG",256),("Poly",2048)]:
    for group in ("first","recent","slot"):
        key = dict(task=task,group=group)
        assert sum(int(x["N"]) for x in table("seq2/coverage") if x["task"]==task and x["group"]==group)==n
        z=get("seq2/outcome",result="all",eq="all",probe="all",**key)
        c=get("check/specificity",**key)
        assert z["N"]==get("seq2/coverage",reason="keep",**key)["N"]==c["N"]
        assert (z["next_wrong"],z["wrong2"])==(c["n1"],c["n2"])
        assert sum(int(x["N"]) for x in table("seq2/outcome") if x["task"]==task and x["group"]==group and x["result"]!="all" and x["eq"]==x["probe"]=="all")==int(z["N"])
for group in ("first","recent","slot"):
    s=[r for r in table("check/exceptions") if r["task"]=="Poly" and r["group"]==group]
    if group=="slot":
        assert len(s)==22
    changed=still=relapse=0
    for r in s:
        p,g,w=[list(map(int,r[k].split())) for k in ("native","truth","wrong")]
        assert len(p)==len(g)==len(w) and all(a!=b for a,b in zip(g,w))
        assert int(p[1:3]==w[1:3])==int(r["wrong2"])
        b=next((i for i in range(1,len(p)) if p[i]==g[i]),-1)
        assert b==int(r["at_return"])
        if b>0:
            changed+=p[b]!=p[b-1]
            still+=p[b]==p[b-1]
            relapse+=p[b:]!=g[b:]
    print(group,len(s),"later match with output changed / unchanged, relapse",changed,still,relapse)
print("PASS", len(scripts),"scripts,",N,"table checks (shared source indices counted per run)")
