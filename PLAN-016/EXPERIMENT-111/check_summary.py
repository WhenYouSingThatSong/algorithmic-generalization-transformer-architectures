"""Check seven-seed summaries against archived experiment 109. No model or private site data."""
import csv,statistics as st
from pathlib import Path
p=Path(__file__).resolve().parent
def rows(path):
    with path.open() as f:return list(csv.DictReader(f))
q=rows(p/"summary.csv")
old=rows(p.parent/"EXPERIMENT-109"/"counts.csv")
table={(x["split"],x["kind"],x["group"],x["arm"]):x for x in q}
assert __debug__ and len(table)==len(q)==68
checks=0
for (sp,k,g,a),r in table.items():
    assert int(r["seeds"])==7 and int(r["n"])>0
    for head in ("order","eq_order","alt_order"):
        if r[head]:assert sum(map(int,r[head].split("/")))==7
    if r["eq_self_lnk"]:
        assert r["eq_self_lnk"].split("/")[0]==r["eq_one_lnk"].split("/")[0]
    if k=="reject" and a=="D" and g=="main":
        assert sum(int(table[sp,k,x,a]["n"]) for x in ("self_changed","in_only","stable"))==int(r["n"])
    if g in ("stable","main","H+0","H+5","H+50"):
        phase=g if g.startswith("H") else "advance"
        part="stable_history" if g=="stable" else "common"
        kind={"accept":"accept1","reject":"reject1","clean":"unchanged"}[k]
        v=[x for x in old if x["split"]==sp and x["arm"]==a and x["role"]==kind
           and x["part"]==part and x["phase"]==phase]
        assert len(v)==7 and sum(int(x["n"]) for x in v)==int(r["n"])
        for name,field in (("base","intact_correct"),("self","self_correct"),("all","in_correct")):
            expected=st.mean(100*(int(x[field])-(0 if name=="base" else int(x["intact_correct"])))/int(x["n"]) for x in v)
            assert abs(expected-float(r[name]))<.005001
            checks+=1
print("PASS",len(q),"summary rows",checks,"historical rates")
