"""Run locally without accelerator or model weights: python -B check86.py."""
from pathlib import Path
from hashlib import sha256
import csv
from collections import Counter

root = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O")

def rows(file):
    with (root / file).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def digest(file):
    return sha256((root / file).read_bytes()).hexdigest()

for line in (root / "verified.sha256").read_text().splitlines():
    sha, name = line.split()
    assert digest(name) == sha, name
omitted = {"base/episodes.csv", "base/detail.csv", "head/raw.csv", "switch/raw.csv",
           "matched/cases.csv", "end/cases.csv", "paths/raw.csv"}
verified = 0
for d in "base head switch matched end follow paths".split():
    for line in (root / d / "checksums.txt").read_text().splitlines():
        f, n, h = line.split()
        file = d + "/" + f
        if file in omitted and not (root / file).exists():
            omitted.remove(file)
            continue
        assert digest(file)==h and len(rows(file))==int(n), file
        verified += 1
assert not omitted
print(verified, "local CSVs checked")
pairs = [r for r in rows("base/pairs.csv") if r["kind"]=="main"]
assert len(pairs)==len(set(r["id"] for r in pairs))==938
assert all(int(r["run3"])<=int(r["back"]) for r in pairs)
assert [sum(int(r[k]) for r in pairs) for k in ("back","run3","end")]==[668,382,622]
for file in ["head/score.csv","end/summary.csv"]:
    data=rows(file)
    for r in data:
        if "original" in r:
            baseline = int(r["original"])
            val = int(r["hit"])
        else:
            s, = [a for a in data if a["mode"]=="native" and all(a[k]==r[k] for k in ("role","shift","group","offset"))]
            baseline = int(s["hits"])
            val = int(r["hits"])
        assert baseline+int(r["gained"])-int(r["lost"])==val
eligible={r["pair"] for r in rows("matched/eligible.csv") if r["reason"]=="kept"}
assert len(eligible)==694
ind=rows("follow/individual.csv")
for r in rows("matched/composition.csv"):
    assert sum(int(r[k]) for k in ("old","mult","prefix","both","other"))==int(r["N"])
for r in rows("follow/persistence.csv"):
    assert int(r["continues"])+int(r["unrelated"])+(int(r["original_path"]) if r["mode"]!="original" else 0)==int(r["hit"])
    if r["group"]=="all" and r["mode"] in ("full","prefix","mult"):
        sub=[v for v in ind if v["role"]==r["role"] and v["mode"]==r["mode"]]
        assert len(sub)==len(eligible) and set(v["pair"] for v in sub)==eligible
        assert sum(int(v["hit"])*int(v["second"]) for v in sub)==int(r["continues"])
        if r["role"]=="id":
            for z in rows("paths/paths.csv"):
                if z["key"]==r["mode"] and z["group"]=="hit1" and z["mode"]=="edited":
                    assert (z["N"],z["new2"])==(r["hit"],r["continues"])
print("PASS natural events, paired gains and losses, crossed values and replay paths")
