"""Pack counters from 111. Per-location values stay on the server."""
import sys,csv,hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
SEEDS=(42,1234,7,2024,2025,2026,7777)
modes="self one all self2 one2 all2 sizeS sizeU sameS sameU".split()
def emit(name,rows):
    with (P/(name+".csv")).open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def pack(sp,sd):
    p=P/f"{sp}-{sd}.npz"
    with np.load(p) as raw:
        x={k:raw[k] for k in raw.files}
    t=x["t"];advance=x["phase"]=="advance"
    same=x["sc"]+x["ac"]==0
    common=x["common"]
    assert np.all((x["uc"]==0)|(x["ac"]>0))
    assert len(set(zip(x["graph"],t,x["role"])))==len(t)
    assert np.all(x["degree"]>=1)
    ref=x["role"]=="reject1"
    simple=x["role"]=="unchanged"
    for key in ("graph","v","u","t","ds","du","common","degree","sc","uc","ac","pair"):
        assert np.array_equal(x[key][ref],x[key][simple])
    kinds={"reject":ref,"accept":x["role"]=="accept1","clean":simple}
    assert not (kinds["accept"]&same).any()
    obs=[];mag=[];extra=[]
    for kind,sel in kinds.items():
        groups={"all":advance,"main":advance&common,"self_changed":advance&common&(x["sc"]>0),
            "in_only":advance&common&(x["sc"]==0)&(x["ac"]>0),
            "stable":advance&common&same,"two":advance&common&(t>=3),"swap":advance&common&x["pair"],
            "both":advance&common&(x["sc"]>0)&(x["uc"]>0),
            "signal_only":advance&common&(x["sc"]==0)&(x["uc"]>0),
            "others_only":advance&common&(x["sc"]==0)&(x["uc"]==0)&(x["ac"]>0)}
        if kind!="accept":
            for k in ("H+0","H+5","H+50"):groups[k]=common&(x["phase"]==k)
        for g,group in groups.items():
            f=sel&group
            if not f.any():continue
            for a in "CD":
                base=x[a+"base"][f]==x["z"][f]
                row=dict(split=sp,seed=sd,kind=kind,group=g,arm=a,n=int(f.sum()),base=int(base.sum()),
                         old=int((x[a+"base"][f]==x["d"][f]).sum()))
                ms=dict(row,degree=x["degree"][f].sum(),sc=x["sc"][f].sum(),uc=x["uc"][f].sum(),ac=x["ac"][f].sum())
                aux=dict(row)
                for m in modes:
                    pred=x[a+m][f]
                    valid=(pred!=-999).all()
                    if m.startswith("same") and g!="swap" or m.endswith("2") and g!="two":valid=False
                    if not valid:
                        row[m]=row[m+"_loss"]=row[m+"_gain"]=""
                        ms[m+"L"]=ms[m+"N"]=ms[m+"K"]=""
                        aux[m+"_old"]=aux[m+"_miss"]=""
                        continue
                    ok=pred==x["z"][f]
                    row[m]=int(ok.sum())
                    row[m+"_loss"]=int((base&~ok).sum())
                    row[m+"_gain"]=int((~base&ok).sum())
                    aux[m+"_old"]=int((pred==x["d"][f]).sum())
                    aux[m+"_miss"]=int((pred<0).sum())
                    for suffix in "LNK":
                        v=x[a+m+suffix][f]
                        ms[m+suffix]=round(v.sum(dtype=np.float64),4) if suffix!="K" else int(v.sum())
                obs.append(row);mag.append(ms);extra.append(aux)
    return obs,mag,extra,dict(split=sp,seed=sd,n=len(t),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
if __name__=="__main__":
    assert __debug__
    data=[[],[],[]];files=[]
    for sp in ("sparse","depth20"):
        for sd in SEEDS:
            a,b,c,f=pack(sp,sd)
            for buf,v in zip(data,(a,b,c)):buf.extend(v)
            files.append(f)
    for name,values in zip(("outcomes","magnitude","answers","sources"),[*data,files]):
        emit(name,values)
        print(name,len(values),flush=True)
