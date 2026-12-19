from pathlib import Path
import csv,statistics as st
root=Path(__file__).resolve().parent
def load(path):
    with open(root/(path+".csv"),encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def key(r):return r["split"],r["seed"],r["arm"]
bias=load("bias")
base={(*key(r),r["step"]):r for r in bias if r["branch"]=="base"}
assert len(bias)==1050 and len(base)==210
old={(r["split"],r["seed"],r["arm"]):r for r in load("../EXPERIMENT-105/counts") if r["hold"]=="short"}
hist={(r["split"],r["seed"],r["arm"][0],r["t"]):r for r in load("../EXPERIMENT-106/curve") if r["arm"] in ["Cs","Ds"] and r["mode"]=="FR"}
for r in bias:
    k=(*key(r),r["step"])
    assert r["H"]==old[key(r)]["FR_0"] and base[k]["right"]==hist[k]["correct"]
    assert int(r["right"])-int(base[k]["right"])==int(r["helped"])-int(r["hurt"])
    assert int(r["held"])<=int(r["retained"])<=int(r["H"])
gs=load("grad")
ref={(r["seed"],r["arm"],r["group"]):r for r in load("../EXPERIMENT-103/heads")}
assert len(gs)==924
diff=[]
for r in gs:
    if r["module"]=="total":
        for k,v in [("distance","distance"),("pred","parent"),("reach","reach"),("all","whole")]:
            diff.append(abs(float(r[k])-float(ref[r["seed"],r["arm"],r["role"]]["batch_"+v])))
assert len(diff)==168 and max(diff)<1e-5
print("PASS",len(base),"reference points,",len(diff),"gradient checks, max absolute error",max(diff))
for arm in "CD":
    print(arm)
    for sd in ("42","1234","7","2024","2025","2026","7777"):
        row=[sd]
        for sp in ["sparse","depth20"]:
            for br in ("base","L1up","L1down","L2up","L2down"):
                r,=[x for x in bias if key(x)==(sp,sd,arm) and x["branch"]==br and x["step"]=="100"]
                v=int(r["right"])-(0 if br=="base" else int(base[sp,sd,arm,"100"]["right"]))
                row.append(format(100*v/int(r["n"]),".2f" if br=="base" else "+.2f"))
        print("| "+" | ".join(row)+" |")
