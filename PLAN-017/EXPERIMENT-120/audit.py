"""Check saved predictions against the exact answers and the original paired table. CPU only."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
from collections import Counter

from pilot import HASHES, LENGTHS, STEPS, N, WORLD, sha


def verify(folder):
    meta = json.loads((folder/"done.json").read_text())
    assert meta["script"] == sha(Path(__file__).with_name("pilot.py"))
    assert meta["summary"] == sha(folder/"summary.csv")
    assert meta["source"] == {str(k):v for k,v in HASHES.items()}
    assert len(meta["runs"]) == 6
    summary = list(csv.DictReader((folder/"summary.csv").open()))
    tab = {(int(row["seed"]),int(row["n"]),int(row["extra"])):row for row in summary}
    assert len(tab) == len(summary) == 2*len(HASHES)*len(LENGTHS)
    rows = []
    common = {}
    transitions = WORLD.transitions.tolist()
    for seed in HASHES:
        runs = [r for r in meta["runs"] if r["seed"]==seed]
        assert {r["arm"] for r in runs} == {"normal","hold"}
        assert len({r["train_hash"] for r in runs}) == 1
        for r in runs:
            stem = f"{seed}-{r['arm']}"
            assert sha(folder/(stem+".pt")) == r["weights"]
            with (folder/(stem+".csv")).open() as log:
                data = list(csv.DictReader(log))
            assert len(data) == STEPS
            for i,step in enumerate(data,1):
                assert i==int(step["step"]) and all(math.isfinite(float(x)) for x in step.values())
                expected = float(step["at_n"])
                if r["arm"]=="hold":
                    expected = (expected + float(step["after_n"]))/2
                assert math.isclose(float(step["loss"]),expected,rel_tol=1e-6,abs_tol=1e-10)
        counts = {n:Counter() for n in LENGTHS}
        seen = set()
        with gzip.open(folder/f"{seed}-paired.jsonl.gz","rt") as raw:
            for line in raw:
                r = json.loads(line)
                n, y = r["n"],r["y"]
                tokens = r["tokens"]
                key = n,r["i"]
                assert r["seed"]==seed and len(tokens)==n and 0<=r["i"]<N and key not in seen
                seen.add(key)
                assert common.setdefault(key,tokens)==tokens
                answer = tokens[0]
                for op in tokens[1:]:
                    answer=transitions[answer][op-WORLD.operator_offset]
                assert answer == y
                c = counts[n]
                c["total"] += 1
                pred = r["pred"]
                assert set(pred)=={"initial","normal","hold"} and all(len(p)==5 for p in pred.values())
                for k in (0,4):
                    for a in pred:
                        c[a,k] += int(pred[a][k]==y)
                    c["gained",k] += int(pred["hold"][k]==y and pred["normal"][k]!=y)
                    c["lost",k] += int(pred["hold"][k]!=y and pred["normal"][k]==y)
                if pred["normal"][0]==pred["hold"][0]==y:
                    c["common"] += 1
                    for a in ("normal","hold"):
                        c[a,"kept"] += int(all(v==y for v in pred[a][1:]))
        for n,c in counts.items():
            assert c["total"]==N
            for k in (0,4):
                ref = tab[seed,n,k]
                assert int(ref["count"])==N
                for name in ("initial","normal","hold","gained","lost"):
                    assert int(ref[name])==c[name,k]
            rows.append([seed,n,c["common"],c["normal","kept"],c["hold","kept"]])
    print("Verified all predictions, 42 paired rows, 6000 steps and 6 weight hashes.")
    print("seed,n,both_correct_at_n,normal_kept_all_4,hold_kept_all_4")
    for row in rows:
        print(*row,sep=",")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
