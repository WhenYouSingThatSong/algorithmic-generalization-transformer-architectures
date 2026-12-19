"""Count checks and descriptive paired comparisons. Percentages average seeds equally."""
from pathlib import Path
import csv,statistics as st,hashlib
P=Path(__file__).resolve().parent
seeds=(42,1234,7,2024,2025,2026,7777)
splits=("sparse","depth20")
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def load(name):
    return {(r["split"],int(r["seed"]),r["kind"],r["group"],r["arm"]):r for r in read(P/(name+".csv"))}
A=load("outcomes");M=load("magnitude");E=load("answers")
def verify():
    assert __debug__ and A.keys()==M.keys()==E.keys()
    src=read(P/"sources.csv")
    assert {(r["split"],int(r["seed"])) for r in src}=={(sp,s) for sp in splits for s in seeds}
    for r in read(P/"pins.csv"):
        assert hashlib.sha256((P/r["file"]).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==r["sha256"]
    for key,r in A.items():
        sp,sd,k,g,a=key
        m=M[key];e=E[key]
        n=int(r["n"]);base=int(r["base"])
        assert n==int(A[sp,sd,k,g,"C"]["n"])>0
        assert all(r[f]==m[f]==e[f] for f in ("n","base","old"))
        assert int(m["degree"])>=n and int(m["ac"])>=int(m["uc"])
        assert abs(float(m["sizeSL"])-float(m["sizeUL"])) < n*1e-5+.0002
        for mode in "self one all self2 one2 all2 sizeS sizeU sameS sameU".split():
            if mode.startswith("same") and g!="swap" or mode.endswith("2") and g!="two":
                assert r[mode]==""
                continue
            v=int(r[mode]);loss=int(r[mode+"_loss"]);gain=int(r[mode+"_gain"])
            assert 0<=v<=n and loss<=base and gain<=n-base and v==base-loss+gain
            assert 0<=int(m[mode+"K"])<=(int(m["degree"]) if mode in ("all","all2") else n)
            if k!="accept":assert int(e[mode+"_old"])==v
            else:assert int(e[mode+"_old"])+int(e[mode+"_miss"])+v<=n
        if g=="main":
            for f in ("n","base","self","one","all"):
                assert int(r[f])==sum(int(A.get((sp,sd,k,sg,a),{}).get(f,0)) for sg in ("self_changed","in_only","stable"))
    checks=0
    ref=P.parent/"EXPERIMENT-109"/"counts.csv"
    if not ref.exists():ref=P.parent/"plan016-h109-v1"/"counts.csv"
    assert hashlib.sha256(ref.read_bytes().replace(b"\r\n",b"\n")).hexdigest()=="9ceb529e1bc5752da457b0890fba94379bb7f61abe0b158cad0fe82287d7093e"
    for v in read(ref):
        if v["role"]=="acceptMore":continue
        g={"all":"all","common":"main","stable_history":"stable"}[v["part"]]
        if v["phase"]!="advance":
            if g!="main":continue
            g=v["phase"]
        k={"accept1":"accept","reject1":"reject","unchanged":"clean"}[v["role"]]
        key=v["split"],int(v["seed"]),k,g,v["arm"]
        if int(v["n"])==0:
            assert key not in A
            continue
        r=A[key]
        for a,b in (("base","intact_correct"),("self","self_correct"),("all","in_correct"),("n","n")):
            assert int(r[a])==int(v[b])
            checks+=1
    print("PASS",len(A),"groups",checks,"historical comparisons")

def group(sp,k,g,a):
    return [A[sp,s,k,g,a] for s in seeds if (sp,s,k,g,a) in A]
def rates(q,mode):
    return [100*int(r[mode])/int(r["n"]) for r in q]
def vec(q,mode):
    return [100*(int(r[mode])-int(r["base"]))/int(r["n"]) for r in q]
def show(sp,k,g,a):
    q=group(sp,k,g,a)
    if not q:return
    modes="self one all sizeS sizeU".split()
    if g=="swap":modes+=["sameS","sameU"]
    if g=="two":modes+=["self2","one2","all2"]
    labels=[a,k,g,len(q),sum(int(r["n"]) for r in q)]
    print(*labels, "base",round(st.mean(rates(q,"base")),3),
          *[mode+" "+format(st.mean(vec(q,mode)),"+.2f") for mode in modes],
          "self<one",sum(int(r["self"])<int(r["one"]) for r in q),
          "sizeS<sizeU",sum(int(r["sizeS"])<int(r["sizeU"]) for r in q))
if __name__=="__main__":
    verify()
    for sp in splits:
        print(sp)
        for a in "CD":
            for k in ("reject","clean","accept"):
                for g in ("all","main","self_changed","in_only","both","signal_only","others_only","stable","two","swap","H+0","H+5","H+50"):
                    show(sp,k,g,a)
