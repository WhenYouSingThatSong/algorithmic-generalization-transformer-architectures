"""Descriptive summaries only, computed next to the archived per-seed files."""
from verify import *
def fmt(x):
    return format(x,".2f")
def mean(x):
    return fmt(st.mean(x))
def direction(x,y):
    v=[a-b for a,b in zip(x,y)]
    return "/".join(map(str,(sum(i<0 for i in v),sum(i==0 for i in v),sum(i>0 for i in v))))
def report(sp,k,g,a):
    q=group(sp,k,g,a)
    if not q:return
    ms=[M[sp,int(x["seed"]),k,g,a] for x in q]
    def mag(mode):
        return "/".join(mean([float(r[mode+c])/int(r["n"]) for r in ms]) for c in "LNK")
    print(sp,k,g,a,len(q),sum(int(x["n"]) for x in q),mean(rates(q,"base")),end=" ")
    for x,y in [("self","one"),("sizeS","sizeU")]+([("sameS","sameU")] if g=="swap" else [("self2","one2")] if g=="two" else []):
        v,w=vec(q,x),vec(q,y)
        print(mean(v),mean(w),direction(v,w),end=" ")
    print("all",mean(vec(q,"all")),end=" ")
    if g=="two":print("all2",mean(vec(q,"all2")),end=" ")
    if a=="D" and k!="clean" and g in ("main","self_changed","in_only","stable","swap","H+50"):
        def avg(field):return mean([int(x[field])/int(x["n"]) for x in ms])
        print("deg/sc/uc/ac",*[avg(f) for f in ("degree","sc","uc","ac")],"L/N/K",*[mag(m) for m in (("sameS","sameU") if g=="swap" else ("self","one","all","sizeS","sizeU"))],end=" ")
    print()

if __name__=="__main__":
    verify()
    for sp in splits:
        for a in "DC":
            for k in ("reject","clean","accept"):
                for g in ("main","self_changed","in_only","stable","two","swap","H+0","H+5","H+50","both","signal_only","others_only"):
                    if (k=="clean" or a=="C") and g not in ("main","stable","swap","two"):continue
                    if k=="accept" and g=="stable":continue
                    report(sp,k,g,a)
