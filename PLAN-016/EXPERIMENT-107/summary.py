from pathlib import Path
import statistics as st,csv
root=Path(__file__).resolve().parent
def read(name):
    with open(root/(name+".csv")) as f:return list(csv.DictReader(f))
def gather(table,split,who,arm,time,key,feature="hit"):
    d={r["seed"]:float(r[feature])/int(r["n"]) for r in table if
       (r["split"],r["first_wrong"],r["arm"],r["time"],r["variant"])==(split,who,arm,time,key)}
    assert len(d)==7
    return [d[k] for k in sorted(d)]
def mean(v):return round(100*st.mean(v),2)
s=read("swap")
h=read("heads")
l=read("lens")
for sp,who in [("sparse","C"),("sparse","D"),("depth20","D"),("depth20","C")]:
    ns=[int(r["n"]) for r in s if r["split"]==sp and r["first_wrong"]==who and r["arm"]==who and r["time"]=="late" and r["variant"]=="base"]
    print(sp,who,len(ns),min(ns),max(ns),sum(ns))
    for k in ("self_h","self_fields","in_h","in_fields","in_all","self_all","all_h","all_fields","rand_h","L1A","L1V","L1AV","L2A","L2V","L2AV","L1Aall","L1Vall","bothA","L1Q","L1K","L2Q","L2K"):
        r=gather(s,sp,who,who,"late",k)
        t=gather(s,sp,who,who,"early",k)
        other=gather(s,sp,who,("D" if who=="C" else "C"),"late",k)
        print(k,mean(r),round(100-mean(t),2),round(100-mean(other),2))
    for a in "CD":
        print(a,"lens late",*[mean(gather(l,sp,who,a,"late",k)) for k in ["h","L1mid","L1end","L2mid","L2end"]])
    for layer in ("L1","L2"):
        for key in ("self","best","dot","bias"):
            z=[]
            for a in "CD":
                for time in ("early","late"):
                    z.append(round(st.mean(x for j in range(4) for x in gather(h,sp,who,a,time,layer+"h"+str(j),key)),4))
            print(layer,key,*z)
