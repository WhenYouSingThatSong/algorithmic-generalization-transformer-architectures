"""Read-only verification of archived counters and matched effects."""
import csv, hashlib, statistics as st
from pathlib import Path
P=Path(__file__).resolve().parent
seeds=(42,1234,7,2024,2025,2026,7777)
splits=("sparse","depth20")
arms=("C2","D2","C4","D4")
pairs=(("C2","D2"),("C4","D4"),("D2","D4"),("C2","C4"))
def rows(path):
    with path.open() as f:return list(csv.DictReader(f))
def data(file,digest):
    p=P/file
    assert hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()==digest
    q=rows(p)
    assert len(q)==56
    return [{k:int(v) if v.isdecimal() else v for k,v in x.items()} for x in q]
nodes=data("nodes.csv","7e81cfbab42cf1fcbcffdcf45fe21906bb3e46db82a01612b4e0d968efb2bf7e")
refs=data("sources.csv","9c3853a4460e1bd774d6decd9684cf2db5b24263b4d2d2e8ba4611d629dc486a")
joint=data("pairs.csv","7cb2e180af03a3bb918148684b2cf81bc557d6586bda195f0aa65602257732e3")
N={(x["split"],x["seed"],x["arm"]):x for x in nodes}
J={(x["split"],x["seed"],x["a"],x["b"]):x for x in joint}
R={(x["split"],x["seed"],x["arm"]):x for x in refs}
prior={}
for xp,l in ((105,"2"),(110,"4")):
    for x in rows(P.parent/f"EXPERIMENT-{xp}"/"counts.csv"):
        if x["hold"]=="short" and x["arm"] in ("C","D"):
            prior[x["split"],int(x["seed"]),x["arm"]+l]=x
pins={(int(x["seed"]),x["arm"]+"4"):x["weight"] for x in rows(P.parent/"EXPERIMENT-110"/"receipts.csv")}
def verify():
    assert __debug__ and len(N)==len(J)==len(R)==56
    for k,r in N.items():
        sp,s,a=k
        assert R[k]["weight"]==R["depth20",s,a]["weight"]
        if a.endswith("4"):assert pins[s,a]==R[k]["weight"]
        x=prior[k]
        assert [r["n"],r["h"],r["end"]]==[int(x[key]) for key in ("nodes","FR_0","FR_100")]
        assert r["h"]==r["lost"]+r["never_lost"]
        assert r["lost"]==r["lost_final"]+r["lost_back_final"]==sum(r["first_"+q] for q in ("clear","safe","bad_other","bad_hit"))
        assert r["n"]-r["h"]==r["never_right"]+r["late"]
        assert r["late"]==r["late_stay"]+r["late_again_end"]+r["late_again_wrong"]
        assert r["late_end"]==r["late_stay"]+r["late_again_end"]
        assert r["end"]==r["h"]-r["lost_final"]+r["late_end"]
        assert r["again"]<=r["back"]<=r["lost"]
        for name in ("late","lost"):
            assert r[name+"5"]<=r[name+"20"]<=r[name+"50"]<=r[name]
    for (sp,s,a,b),r in J.items():
        assert sum(r[k] for k in ("cc","ww","cw","wc"))==r["n"]
        for side,model,t in (("a",a,"cw"),("b",b,"wc")):
            x=N[sp,s,model]
            assert x["h"]==r["cc"]+r[t]
            assert sum(r[k+"_"+side+"_end"] for k in ("cc","ww","cw","wc"))==x["end"]
            for de in ("same","first"):
                assert r[de+"_"+side+"_keep"]+r[de+"_"+side+"_follow"]<=r[de]
        assert r["first"]<=r["cc"]
def diff(q,k):
    return 100*(q[k+"_b_end"]-q[k+"_a_end"])/q["n"]
def show():
    for sp in splits:
        for a in arms:
            q=[N[sp,s,a] for s in seeds]
            print(sp,a, "mean % nodes")
            print(" ".join(f"{k}={st.mean(100*x[k]/x['n'] for x in q):.2f}" for k in q[0] if k not in ("n","arm","split","seed","opportunities","follow")))
            for top,den in (("lost","h"),("back","lost"),("again","back"),("late","n-h"),("late_end","n-h"),("first_bad_hit","lost")):
                print(top,round(st.mean(100*x[top]/(x["n"]-x["h"] if den=="n-h" else x[den]) for x in q),2),end=" ")
            print()
        for a,b in pairs:
            q=[J[sp,s,a,b] for s in seeds]
            print(sp,a,b,"H+100 differences in pp, by H group")
            for k in ("cc","ww","cw","wc"):
                v=[diff(r,k) for r in q]
                print(k,round(st.mean(v),3),[round(x,2) for x in v])
            for k in ("same","first","cc","ww"):
                print(k,"pooled n",sum(r[k] for r in q),"mean % within cohort")
                for name in (("keep","follow") if k in ("same","first") else ("end","lost","back","again") if k=="cc" else ("end","late","relapse")):
                    v=[[100*r[k+"_"+side+"_"+name]/r[k] for r in q if r[k]] for side in "ab"]
                    print(name,*[round(st.mean(z),2) if z else None for z in v],"n+",sum(y>x for x,y in zip(*v)),"of",len(v[0]))
if __name__=="__main__":
    verify()
    show()
    print("PASS")
