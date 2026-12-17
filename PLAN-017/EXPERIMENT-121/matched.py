"""Paired test on the exact same starting answer; read EXPERIMENT-120 only."""
import sys,json,gzip,csv
from collections import Counter
from pathlib import Path

def review(root):
    writer=csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow("seed,n,current,denom,normal_constant,hold_constant,normal_only,hold_only,normal_last2,hold_last2,normal_final,hold_final".split(","))
    for seed in (17,18,19):
        tab={}
        with gzip.open(root/f"{seed}-paired.jsonl.gz","rt") as raw:
            for line in raw:
                r=json.loads(line)
                a,b=(r["pred"][m] for m in ("normal","hold"))
                assert len(a)==len(b)==5
                y=r["y"]
                if a[0]!=b[0]:
                    continue
                label="correct" if a[0]==y else ("wrong" if 0<=a[0]<16 else "other")
                u=len(set(a))==1
                v=len(set(b))==1
                c=tab.setdefault((r["n"],label),Counter())
                c.update(dict(N=1,normal=u,hold=v,no=u and not v,ho=v and not u,
                              n2=a[-2:]==[y,y],h2=b[-2:]==[y,y],nf=a[-1]==y,hf=b[-1]==y))
        for (n,label),c in sorted(tab.items()):
            assert c["hold"]-c["normal"]==c["ho"]-c["no"]
            writer.writerow([seed,n,label]+[int(c[k]) for k in "N normal hold no ho n2 h2 nf hf".split()])

if __name__=="__main__":
    review(Path(sys.argv[1]))
