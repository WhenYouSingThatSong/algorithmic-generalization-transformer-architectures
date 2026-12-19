from pathlib import Path
import csv,statistics as s
root=Path(__file__).resolve().parent
def rows(f):
    with (root/(f+".csv")).open() as g:return list(csv.DictReader(g))
a=rows("pulse"); b=rows("edge")
assert len(a)==len(b)==448
for u,v in zip(a,b):
    assert all(u[k]==v[k] or abs(float(u[k])-float(v[k]))<1e-5 for k in u)
print("PASS replay, 448 groups")
for sp in ("sparse","depth20"):
 for d in ("-1","1"):
    for arm in "CD":
        q=[x for x in b if x["split"]==sp and x["partition"]=="rest400" and x["zone"]=="critical" and x["delta"]==d and x["arm"]==arm]
        for t in ("clean","dirty"):
            items=[x for x in q if x["start"]==t]
            assert len(items)==7
            print(sp,arm,d,t,*[round(s.mean(100*float(x[k])/float(x["n"]) for x in items),2) for k in ("lens1mid","lens1end","lens2mid","lens2end","base_bad","L2edge_bad","L2rest_bad","L2A_bad")],*[sum(float(x[k])>float(x['base_bad']) for x in items) for k in ("L2edge_bad","L2rest_bad","L2A_bad")])
