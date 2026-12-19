"""Local cross-checks of 106 against the archived counts from 104 and 105."""
import csv
from pathlib import Path

root = Path(__file__).resolve().parent
seeds = [42,1234,7,2024,2025,2026,7777]

def table(name, key):
    with (root / (name+".csv")).open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    data = {tuple(r[k] for k in key.split()):r for r in rows}
    assert len(rows)==len(data)
    return data

curve=table("curve","split seed arm mode t")
ref=table("../EXPERIMENT-105/counts","split seed arm hold")
assert len(curve)==2268
for (sp,sd,a,mode,t),r in curve.items():
    if t in {"0","5","20","50","100"}:
        old=ref[sp,sd,a[0],dict(s="short",n="none",l="long")[a[1]]]
        assert r["correct"]==old[mode+"_"+t] and r["nodes"]==old["nodes"]
p=table("pair","split seed pair")
ex=table("exposure","split seed pair phase")
enc=table("../EXPERIMENT-104/encounter","split seed phase zone")
assert len(p)==147 and len(ex)==294
for (sp,sd,ab),r in p.items():
    l,h=ab.split("_")
    v={k:int(x) for k,x in r.items() if k not in ("split","pair")}
    assert v["win"]+v["loss"]+v["tie"]==500
    for col,t in [("hgap","0"),("fgap","100")]:
        assert v[col]==int(curve[sp,sd,h,"FR",t]["correct"])-int(curve[sp,sd,l,"FR",t]["correct"])
    for x in ("l_","r_"):
        assert v[x+"held"]+v[x+"broken"]==v[x+"end"]+v[x+"never"]+v[x+"relost"]==v["common"]
    for ph in ("pre","post"):
        row=ex[sp,sd,ab,ph]
        assert sum(int(row[k+"_gap"]) for k in ("clear","left","right","both"))==v["hgap" if ph=="pre" else "both_ok_gap"]
        if ab=="Cs_Ds":
            old=enc[sp,sd,ph,"both_same"]
            assert row["same"]==old["n"] and row["same_both"]==old["tie"]
            for k,x in (("same_l","c_only"),("same_r","d_only")):
                assert int(row[k])==int(old[x])+int(old["tie"])
q=table("pulse","split seed pair arm anchor kind delta")
assert len(q)==1260
for (sp,sd,ab,a,t,kind,d),row in q.items():
    other=next(x for x in ab.split("_") if x!=a)
    b=q[sp,sd,ab,other,t,kind,d]
    assert all(row[x]==b[x] for x in ("n","direct","critical"))
    assert int(row["crit_hurt"])<=int(row["direct_hurt"])<=int(row["direct"])
h=table("hidden_pair","split seed arm anchor mode t")
assert len(h)==2016
for r in h.values():
    assert int(r["correct"])==int(r["clean"])+int(r["helped"])-int(r["hurt"])
m=table("local","split seed pair state")
assert len(m)==168
for (sp,sd,ab,state),r in m.items():
    assert int(r["n"])<=int(r["total"])
    if state=="minus1":
        assert int(r["n"])<=int(m[sp,sd,ab,"revise"]["n"])
print("PASS: 1260 reference counts, 42 encounter strata, 147 pairs, 1260 pulses, 2016 branches, 168 local rows.")
