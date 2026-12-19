"""Verify the local EXPERIMENT-085 delivery. Python 3, standard library only."""
from collections import Counter
from pathlib import Path
import csv
from hashlib import sha256

root = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O")


def rows(file):
    with (root / file).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def digest(file):
    return sha256((root / file).read_bytes()).hexdigest()


scripts = (root / "scripts.sha256").read_text().splitlines()
for line in scripts:
    h, file = line.split()
    assert digest(file) == h, file
kept = remote = 0
for d in "scan test natural_final fresh recheck084 address paired probecheck".split():
    for line in (root / d / "checksums.txt").read_text().splitlines():
        name, n, h = line.split()
        f = d + "/" + name
        if not (root / f).exists() and name in ("inputs.csv", "trials.csv", "baseline.csv", "case.csv"):
            remote += 1
            continue
        assert digest(f) == h and len(rows(f)) == int(n), f
        kept += 1
print(len(scripts), "scripts,", kept, "local tables,", remote, "server-only tables")
pos = rows("test/positions.csv")
for key, n, hits in [("Poly19",586,[517,6,536,562,13]), ("KG17",680,[0,606,607,4,3]),
                     ("KG18",532,[131,124,409,197,6])]:
    for mode, count in zip(["focus","eq","focus_eq","ops","except_focus","full"], hits+[n]):
        group = [r for r in pos if r["task"]+r["seed"] == key and r["mode"] == mode and r["subset"] == "aligned"]
        assert sum(int(r["N"]) for r in group) == n
        assert sum(int(r["donor"]) for r in group) == count
check = rows("probecheck/check.csv")
for data, a, b, c, e in [("old",84,84,36,29), ("fresh",175,175,73,73), ("new",307,307,154,140)]:
    group = [r for r in check if r["data"] == data]
    assert len(set(r["i"] for r in group)) == len(group) == a+c
    for k, size, hits in [("back",a,b), ("not_back",c,e)]:
        part = [r for r in group if r["kind"] == k]
        assert len(part) == size and sum(int(r["hit"]) for r in part) == hits
        assert all((r["next_read"] == r["next_true"]) == (k=="back") for r in part)
    if data == "new":
        continue
    d = "natural_final" if data == "old" else "fresh"
    sub = [r for r in rows(d+"/decode.csv") if r["place"] == "focus" and r["shift"] == "0"]
    assert Counter(r["kind"] for r in sub) == dict(back=a, follows=3 if data=="old" else 8, other=33 if data=="old" else 65)
    assert {(r["id"],r["t"],r["current"]) for r in sub} == {(r["i"],r["t"],r["hit"]) for r in group}
    for mode in ("baseline","force","exchange","prev","next"):
        pairs = [r for r in rows("paired/paired.csv") if r["data"]==data and r["mode"]==mode]
        head, = [r for r in rows("address/address.csv") if r["data"]==data and r["mode"]==mode and r["shift"]=="0" and r["kind"]=="errors"]
        assert sum(int(r["N"])*int(r["fixed"]) for r in pairs) == int(head["hit"])
        assert sum(int(r["both"])+int(r["lost"]) for r in pairs)==a
        assert sum(int(r["both"])+int(r["gained"]) for r in pairs)==int(head["after"])
        assert sum(int(r["neither"])+int(r["gained"]) for r in pairs)==c
print("PASS positions, natural events, probe replay and paired attention counts")
