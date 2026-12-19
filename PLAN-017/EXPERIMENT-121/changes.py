"""Read EXPERIMENT-120's final five predictions only. No model calls."""
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

ARMS = ("initial", "normal", "hold")
SIZES = (12,20,24,28,32,36,48)


def review(root):
    summary = root / "summary.csv"
    assert hashlib.sha256(summary.read_bytes()).hexdigest() == json.loads((root / "done.json").read_text())["summary"]
    table = {(int(r["seed"]),int(r["n"]),int(r["extra"])):r for r in csv.DictReader(summary.open())}
    assert len(table) == 42
    shared = {}
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("seed,n,arm,total,start,end,held4,right_to_wrong,wrong_to_right,wrong_to_last2,wrong_any_hit,right_relapse_then_right,both_wrong,bw_any_hit,bw_last2,bw_end,bw_unchanged_wrong".split(","))
    for seed in (17,18,19):
        cells = {(n,a):Counter() for n in SIZES for a in ARMS}
        seen=set()
        with gzip.open(root / f"{seed}-paired.jsonl.gz","rt") as raw:
            for line in raw:
                row=json.loads(line)
                n,y = row["n"],row["y"]
                key = (n,row["i"])
                assert key not in seen and row["seed"]==seed
                seen.add(key)
                assert shared.setdefault(key,(row["tokens"],y)) == (row["tokens"],y)
                preds=row["pred"]
                both_wrong=all(preds[a][0]!=y for a in ("normal","hold"))
                for a in ARMS:
                    seq=preds[a]
                    assert len(seq)==5
                    ok=[v==y for v in seq]
                    c=cells[n,a]
                    c.update(dict(total=1,start=ok[0],end=ok[-1],held4=all(ok),
                                  rw=ok[0] and not ok[-1],wr=not ok[0] and ok[-1],
                                  w2=not ok[0] and all(ok[-2:]),wa=not ok[0] and any(ok),
                                  relapse=ok[0] and not all(ok) and ok[-1]))
                    if both_wrong:
                        c.update(dict(bw=1,ba=any(ok),b2=all(ok[-2:]),be=ok[-1],
                                      same=len(set(seq))==1 and not ok[0]))
        for (n,a),c in cells.items():
            assert c["total"]==512 and c["end"]==c["start"]-c["rw"]+c["wr"]
            assert c["end"]==c["held4"]+c["relapse"]+c["wr"]
            assert int(table[seed,n,0][a])==c["start"] and int(table[seed,n,4][a])==c["end"]
            out.writerow([seed,n,a]+[c[k] for k in "total start end held4 rw wr w2 wa relapse".split()]+
                         ([c[k] for k in "bw ba b2 be same".split()] if a!="initial" else [""]*5))


if __name__ == "__main__":
    review(Path(sys.argv[1]))
