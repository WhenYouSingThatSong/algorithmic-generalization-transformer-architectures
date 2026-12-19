"""Check small receipts and show paired counts. No model or device required."""
import csv
import hashlib
import math
import re
import statistics
from pathlib import Path

root = Path(__file__).resolve().parent
seeds = (42, 1234, 7, 2024, 2025, 2026, 7777)
nodes = {"sparse": 11230, "depth20": 46618, "test_id": 11032}
expected = {"snapshot.csv": "e2c4c07730210555e243221a762458f508f3fe714d76b5be0fd18549af031804", "receipts.csv": "57225c911d1e4f63d87515cf35505308c2ff1814cb0eaeb63bc7b141b648f31e",
            "prefix.csv": "3cc0dfecedb0a876a01200f93f9d7ccec5370dcea7bd0a2e5a58727a12f193d3"}
if not __debug__:
    raise RuntimeError("Checks require assertions")
for file, digest in expected.items():
    assert hashlib.sha256((root / file).read_bytes().replace(b"\r\n",b"\n")).hexdigest() == digest

def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))

r = read(root / "receipts.csv")
assert len(r) == len(set(x["weight"] for x in r)) == 14
assert {(int(x["seed"]), x["arm"]) for x in r} == {(s, a) for s in seeds for a in "CD"}
assert len({x["val_n"] for x in r}) == 1
for x in r:
    assert re.fullmatch("[0-9a-f]{64}", x["weight"]) and int(x["steps"]) == 6250
    assert 0 <= int(x["val_correct"]) <= int(x["val_n"])
    assert 0 <= int(x["clipped"]) <= 6250 and math.isfinite(float(x["max_preclip"]))
    assert float(x["train_seconds"]) > 0 and int(x["peak"]) > 0
    active, stable, changed = [int(x[k]) for k in ("active","stable","changed")]
    assert active >= 0 and stable >= 0 and 0 <= changed <= active + stable
    assert active == stable == 0 if x["arm"] == "C" else active > 0 and stable > 0
assert sum(int(x["active"]) + int(x["stable"]) for x in r) == 245158
prefix = read(root / "prefix.csv")
assert len(prefix) == 7 and tuple(int(x["seed"]) for x in prefix) == seeds
for x in prefix:
    for a in "CD":
        y = next(row for row in r if row["arm"] == a and row["seed"] == x["seed"])
        assert int(x[a+"_E10"]) == int(y["val_n"]) - int(y["val_correct"])
for a in "CD":
    rows = [x for x in r if x["arm"] == a]
    print(a, "val errors", [int(x["val_n"]) - int(x["val_correct"]) for x in rows], "of", rows[0]["val_n"])
    for key in ("train_seconds","peak","max_preclip","clipped","active","stable","changed"):
        v = [float(x[key]) for x in rows]
        print(key, min(v), statistics.median(v), max(v), sum(v))

def table(path):
    q = [x for x in read(path) if x["hold"] == "short" and x["arm"] in ("C", "D")]
    t = {(x["split"], int(x["seed"]), x["arm"]): x for x in q}
    missing = {(sp,7777,"D") for sp in nodes} if path.name == "snapshot.csv" else set()
    assert len(q) == len(t) == 42 - len(missing)
    assert set(t) == {(sp,s,a) for sp in nodes for s in seeds for a in "CD"} - missing
    for sp, n in nodes.items():
        for a in "CD":
            for s in seeds:
                if (sp,s,a) in missing:
                    continue
                row = t[sp,s,a]
                assert int(row["nodes"]) == n
                for mode in ("FR","TF"):
                    for k in (0,5,20,50,100):
                        assert 0 <= int(row[f"{mode}_{k}"]) <= n
    return t
old = table(root.parent / "EXPERIMENT-105" / "counts.csv")
new = table(root / "snapshot.csv")
seeds = seeds[:-1]
print("Interim comparison, excluding 7777 in both designs",seeds)
for sp,n in nodes.items():
    for mode in ("FR","TF"):
        for k in (0,5,20,50,100):
            def value(t,a,s):
                return int(t[sp,s,a][f"{mode}_{k}"])
            def deltas(t,s):
                return value(t,"D",s) - value(t,"C",s)
            v = [deltas(new,s) for s in seeds]
            w = [deltas(new,s) - deltas(old,s) for s in seeds]
            def signs(q):
                return (sum(x>0 for x in q), sum(x==0 for x in q), sum(x<0 for x in q))
            def mean(t,a):
                return statistics.mean(value(t,a,s) for s in seeds) * 100 / n
            print(sp, mode, k, "new D-C", signs(v), "change", signs(w),
                  *[round(mean(t,a),3) for t in (old,new) for a in "CD"],
                  round(statistics.mean(v)*100/n,3), round(statistics.mean(w)*100/n,3))
print("PASS")
