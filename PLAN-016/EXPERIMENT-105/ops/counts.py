"""Run from the remote experiment directory. Redirect stdout to a CSV."""
from pathlib import Path as P
import json,csv,hashlib,statistics as st
def read(p): return json.loads(p.read_text())
def h(p): return hashlib.sha256(p.read_bytes()).hexdigest()
old=P("../plan014-frozen-h100-v1/cases")
ref=read(old/"done.json")["files"]
seeds=[42,1234,7,2024,2025,2026,7777]
nodes={"sparse":11230,"depth20":46618,"test_id":11032}
M={}
T={}
for a,l in [("C","none"),("D","none"),("C","long"),("D","long"),("C","short"),("D","short"),("A","short"),("C0","short")]:
 for s in seeds:
  if l!="short":
   p=P("runs")/f"{a}-{l}-{s}"
   tr=read(p/"trained.json")
   ev=read(p/"evaluated.json")
   assert (tr["seed"],tr["arm"],tr["hold"])==(s,a,l)
   assert ev["checkpoint"]==tr["hashes"]["last.pt"]==h(p/"last.pt")
   assert ev["code"]==h(P("ops/evaluate.py"))
   assert sum(1 for _ in (p/"steps.jsonl").open())==6250
   T[a,l,s]=tr
  for x,n in nodes.items():
   q=old/f"{a}-{s}-{x}" if l=="short" else p/x
   r=q/"rounds.csv"
   if l=="short":
    assert ref[str(r.relative_to(old))]==h(r)
   else:
    z=read(q/"done.json")
    assert z["checkpoint"]==ev["checkpoint"] and z["graphs"]==500 and z["through"]==100
    assert h(q/"done.json")==dict((v["split"],v["receipt"]) for v in ev["results"])[x]
    assert z["files"]["rounds.csv"]==h(r)
   rows=list(csv.DictReader(r.open()))
   assert len(rows)==202 and all(int(row["nodes"])==n for row in rows)
   for row in rows:
    M[x,l,a,s,row["mode"],int(row["offset"])]=int(row["correct"])
cuts=[0,5,20,50,100]
print("split,hold,arm,seed,nodes,"+",".join(m+"_"+str(t) for m in ("FR","TF") for t in cuts))
for x,n in nodes.items():
 for a,l in [("C","none"),("D","none"),("C","short"),("D","short"),("C","long"),("D","long"),("A","short"),("C0","short")]:
  for s in seeds:
   print(x,l,a,s,n,*(M[x,l,a,s,m,t] for m in ("FR","TF") for t in cuts),sep=",")
