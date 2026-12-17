from summary import gather,s,l,h,mean
from pathlib import Path
import statistics as st,csv
root=Path(__file__).resolve().parent
for sp,who in [("sparse","C"),("sparse","D"),("depth20","D"),("depth20","C")]:
    print(sp,who)
    for key,ref in [("in_all","self_all"),("L1V","L1A"),("L1AV","L1V"),("L2V","L2A"),("L1K","L1Q")]:
        for t in ("late","early"):
            z=[(a-b)*(1 if t=="late" else -1) for a,b in zip(gather(s,sp,who,who,t,key),gather(s,sp,who,who,t,ref))]
            print(t,key,ref,sum(a>0 for a in z),mean(z))
    for a in "CD":
        print(a,"early",*[mean(gather(l,sp,who,a,"early",k)) for k in ("h","L1mid","L1end","L2mid","L2end")])
        for layer in ("L1","L2"):
            delta=[sum(z)/4 for z in zip(*[[y-x for x,y in zip(gather(h,sp,who,a,"early",layer+"h"+str(j),"self"),gather(h,sp,who,a,"late",layer+"h"+str(j),"self"))] for j in range(4)])]
            print(layer,"self decreased",sum(y<0 for y in delta))
