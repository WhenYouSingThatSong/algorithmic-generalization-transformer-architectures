"""Review the mutually exclusive H groups, recurrent events, and sensitivity to seed 2025."""
from verify import *
verify()
for sp in splits:
    for a,b in pairs:
        print(sp,a,b,"pp in all nodes")
        for sample in (seeds,[s for s in seeds if s!=2025]):
            group=[J[sp,s,a,b] for s in sample]
            def gap(k):
                return st.mean(100*(N[sp,s,b][k]-N[sp,s,a][k])/N[sp,s,a]["n"] for s in sample)
            print(len(sample), "start - lost + late = end",*[round(gap(k),3) for k in ("h","lost_final","late_end","end")])
            print("both correct, both wrong, A only, B only",*[round(st.mean(diff(r,k) for r in group),3) for k in ("cc","ww","cw","wc")])
            assert abs(gap("end")-sum(st.mean(diff(r,k) for r in group) for k in ("cc","ww","cw","wc")))<1e-9
        for k in ("first_clear","first_safe","first_bad_other","first_bad_hit"):
            v=[100*(N[sp,s,a][k]-N[sp,s,b][k])/N[sp,s,a]["n"] for s in seeds]
            print(k,"a-b",round(st.mean(v),3),sum(i>0 for i in v))
        for k,top,den in (("cc","back","lost"),("cc","again","back"),("ww","relapse","late")):
            v=[]
            for side in "ab":
                q=[J[sp,s,a,b] for s in seeds]
                def read(r,f):return r[k+"_"+side+"_"+f]
                v.append([100*read(r,top)/read(r,den) if read(r,den) else None for r in q])
                vals=[x for x in v[-1] if x is not None]
                print(k,side,top,den,round(st.mean(vals),2) if vals else None,sum(read(r,den) for r in q),len(vals))
            print("b lower",sum(y<x for x,y in zip(*v) if x is not None and y is not None))
        for s in seeds:
            r=J[sp,s,a,b]
            x,y=N[sp,s,a],N[sp,s,b]
            print(s,*[format(i,"+.2f") for i in (100*(y["end"]-x["end"])/x["n"],diff(r,"cc"),diff(r,"ww"))],
                  "first matching wrong proposal",r["first"],r["first_a_keep"],r["first_b_keep"])
print("PASS")
