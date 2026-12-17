"""First hits, later losses and final hits for all and matched branches."""
import csv, sys, gzip, json
from collections import Counter
from pathlib import Path


def review(root):
    out = csv.writer(sys.stdout, lineterminator="\n")
    names = "N hit1 hit2 hit3 hit4 ever last lost any_relapse".split()
    out.writerow(["seed","n","subset","model"]+names)
    for seed in (17,18,19):
        cells = {}
        with gzip.open(root/f"{seed}-paired.jsonl.gz","rt") as raw:
            for line in raw:
                r = json.loads(line)
                assert seed == r["seed"]
                a,b = (r["pred"][m] for m in ("normal","hold"))
                y = r["y"]
                labels = ["all"]
                if a[0]!=y and b[0]!=y:
                    labels.append("both_wrong")
                    if a[0]==b[0] and 0<=a[0]<16:
                        labels.append("same_wrong")
                for subset in labels:
                    for key,p in r["pred"].items():
                        assert len(p)==5
                        c=cells.setdefault((r["n"],subset,key),Counter())
                        c["N"]+=1
                        if y in p[1:]:
                            t=p[1:].index(y)+1
                            c[f"hit{t}"]+=1
                            c["ever"]+=1
                            c["last"]+=p[-1]==y
                            c["lost"]+=p[-1]!=y
                            c["any_relapse"]+=any(v!=y for v in p[t+1:])
        for k,c in sorted(cells.items()):
            assert c["ever"]==c["last"]+c["lost"]==sum(c[f"hit{i}"] for i in range(1,5))
            out.writerow([seed,*k]+[c[v] for v in names])


if __name__=="__main__":
    review(Path(sys.argv[1]))
