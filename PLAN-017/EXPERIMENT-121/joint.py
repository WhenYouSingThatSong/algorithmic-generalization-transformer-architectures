"""Cross-tab of the two post-training arms on the same wrong readout at n."""
import csv, gzip, json, sys
from collections import Counter
from pathlib import Path


def status(a, target):
    if a[-1] == target:
        return "right"
    return "fixed" if len(set(a)) == 1 else "moved"


def review(root):
    out = csv.writer(sys.stdout, lineterminator="\n")
    labels = ("fixed", "moved", "right")
    out.writerow(["seed","n","total"]+[f"{a}_to_{b}" for a in labels for b in labels])
    for seed in (17,18,19):
        pairs = {}
        with gzip.open(root / f"{seed}-paired.jsonl.gz", "rt") as f:
            for line in f:
                r = json.loads(line)
                a,b = (r["pred"][m] for m in ("normal","hold"))
                assert r["seed"] == seed and len(a)==len(b)==5
                cell = pairs.setdefault(r["n"], Counter())
                if a[0]==b[0] and 0<=a[0]<16 and a[0]!=r["y"]:
                    cell[status(a,r["y"]), status(b,r["y"])] += 1
        for n,c in sorted(pairs.items()):
            out.writerow([seed,n,sum(c.values())]+[c[a,b] for a in labels for b in labels])


if __name__=="__main__":
    review(Path(sys.argv[1]))
