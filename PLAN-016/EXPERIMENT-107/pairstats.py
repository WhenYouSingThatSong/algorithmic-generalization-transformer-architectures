from pathlib import Path
import csv,statistics as st
r=list(csv.DictReader(open(Path(__file__).resolve().parent/"pulse.csv")))
assert len(r)==448
for sp in ("sparse","depth20"):
    for part in ("first100","rest400"):
        for zone in ("all","critical"):
            for d in ("-1","1"):
                def group(a,k):
                    sub=sorted([x for x in r if (x['split'],x['partition'],x['delta'],x['zone'],x['arm'],x['start'])==(sp,part,d,zone,a,k)],key=lambda x:x["seed"])
                    assert len(sub)==7
                    return sub
                ds=[group(a,k) for a in "CD" for k in ("clean","dirty")]
                assert all([x["n"] for x in q]==[x["n"] for x in ds[0]] for q in ds)
                assert all(float(x["base_bad"])==0 for q in ds[::2] for x in q)
                def mean(q,k):
                    return round(st.mean(float(x[k])/float(x["n"]) for x in q)*(1 if "msg" in k or "margin" in k else 100),2)
                print(sp,part,zone,d,sum(float(x["n"]) for x in ds[0]),*(sum(float(x["base_bad"]) for x in q) for q in ds[1::2]),*[mean(q,"base_bad") for q in ds[1::2]],sum(float(y["base_bad"])<float(x["base_bad"]) for x,y in zip(ds[1],ds[3])))
                if part=="rest400" and zone=="critical":
                    for k in ("edge1","edge2","msg1","msg2","base_margin","L1A_bad","L1V_bad","L1AV_bad","L2A_bad","L2V_bad","L2AV_bad"):
                        print(k,*[mean(q,k) for q in ds])
                    print("C clean plus dirty values worse than plus dirty A",sum(float(x["L1V_bad"])>float(x["L1A_bad"]) for x in ds[0]))
                    print("C dirty plus clean values better than plus clean A",sum(float(x["L1V_bad"])<float(x["L1A_bad"]) for x in ds[1]))
