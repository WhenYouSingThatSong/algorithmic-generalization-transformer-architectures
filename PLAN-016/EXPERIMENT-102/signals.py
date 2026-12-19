"""Read only. From server repo root, python -B path/to/signals.py > signals.csv.
Reconstruct one synchronous oracle step at actual training sites, not model losses.
"""
import csv
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def check(ok, info):
    if not ok:
        raise ValueError(info)


root = Path("PLAN-014/results-s2-d01")
manifest = json.loads((root / "manifest.json").read_text())
with np.load("tmp/plan014-stage1-wide-cache/train.npz") as data:
    m = json.loads(str(data["meta"]))
    dig = hashlib.sha256()
    data_arrays = []
    for name in ("index", "neighbors", "weights", "distance", "parent_bits"):
        x = data[name]
        dig.update(str((name, x.dtype.str, x.shape)).encode())
        dig.update(memoryview(x).cast("B"))
        data_arrays.append(x.astype(np.int64))
    check(dig.hexdigest() == m["payload_sha256"] ==
          "22b16bdbf40534185feac85dd2e32aa3de2c86ba36fc9635389553abd0b9d07e", m)
index, neighbors, weights, dist, bits = data_arrays


def events(seed):
    def read(file):
        rel = f"seed-{seed}/{file}"
        raw = (root / rel).read_bytes()
        check(hashlib.sha256(raw).hexdigest() == manifest[rel], rel)
        return raw

    done = json.loads(read("done.json"))
    tr = done["training"]
    raw = gzip.decompress(read("steps.jsonl.gz"))
    check(done["seed"] == seed and hashlib.sha256(raw).hexdigest() == tr["files"]["steps.jsonl"], seed)
    count = 0
    for step, line in enumerate(raw.splitlines(), 1):
        r = json.loads(line)
        check(step == r["step"] and (step >= 1876) == ("transfers" in r), step)
        for e in r.get("transfers", []):
            yield e
            count += 1
    check(step == 6250 and count == tr["events"], (step, count))


def compute(batch):
    def col(k):
        return np.asarray([e[k] for e in batch])

    gid = col("graph") - m["seed_start"]
    check(((gid >= 0) & (gid < len(index))).all(), "index")
    start, label, n, src, _, H = index[gid, :6].T
    t, v, u, delta = [col(k) for k in ("t", "target", "donor", "delta")]
    check(((t < H) == (col("phase") == "active")).all(), "phase")
    i = np.arange(len(batch))
    j = np.arange(n.max())[None, :]
    pos = np.minimum(j, n[:, None]-1)
    valid = (j < n[:, None]) & (j != src[:, None])
    before = dist[(label+n*np.minimum(t,H))[:,None]+pos]
    nxt = (label+n*np.minimum(t+1,H))[:,None]+pos
    truth = dist[nxt]
    check(((before[i,v] == col("truth")) & (before[i,u] == col("truth")+delta)
           & (before[i,v] >= 0) & (before[i,u] >= 0) & valid[i,v] & valid[i,u]).all(), "site")
    nbr = neighbors[start[:,None]+pos]
    w = weights[start[:,None]+pos]

    def calc(d):
        prev = d[i[:,None,None],nbr]
        cand = np.where((nbr>=0) & (prev>=0),prev+w,10**6)
        minimum = cand.min(2)
        y = np.where(minimum==10**6,-1,minimum)
        parents = ((cand == y[:,:,None]) * (1 << np.arange(w.shape[-1]))).sum(2)
        return y, parents

    clean, par = calc(before)
    check(((clean==truth) | ~valid).all() and ((par==bits[nxt]) | ~valid | (truth<0)).all(), "oracle")
    changed = before.copy()
    changed[i,v] = before[i,u]
    out, new_par = calc(changed)
    bad = valid & (out != truth)
    check((~bad | (nbr == v[:,None,None]).any(2)).all(), "outside neighbors")
    check(not bad[i,v].any() and not (valid & ((truth < 0) != (out < 0))).any(), "target/reach")
    cnt = bad.sum(1)
    stay = (before==truth)
    new = (before<0) & (truth>=0)
    revise = (before>truth) & (truth>=0)
    check((~bad | stay | new | revise).all(), "partition")
    return dict(n=np.ones_like(t), changed=col("changed"), both_ok=col("target_ok") & col("donor_ok"),
                target_next_equal_donor=(truth[i,v]==before[i,u]), target_due_drop=revise[i,v],
                no_spread=cnt==0, one=cnt==1, multi=cnt>=2, wrong=cnt, stay=(bad&stay).sum(1),
                new=(bad&new).sum(1), revise=(bad&revise).sum(1),
                wrong_clean_parent_still_opt=(bad & ((par & new_par)!=0)).sum(1),
                wrong_unique_same_parent=(bad & (par==new_par) & ((par & (par-1))==0)).sum(1),
                urgent_same_parent=(bad & ~stay & (par==new_par) & ((par & (par-1))==0)).sum(1),
                same_distance_disjoint=(valid & (truth>=0) & ~bad & ((par & new_par)==0)).sum(1))


def summary():
    for seed in (42,1234,7,2024,2025,2026,7777):
        rows = list(events(seed))
        groups = defaultdict(Counter)
        for k in range(0,len(rows),2048):
            b = rows[k:k+2048]
            stats = compute(b)
            for idx, e in enumerate(b):
                key = (e["phase"], e["delta"])
                groups[key].update({field:int(col[idx]) for field,col in stats.items()})
        for (phase, delta), vals in sorted(groups.items()):
            yield dict(seed=seed, phase=phase, delta=delta, **vals)


if __name__ == "__main__":
    rows = list(summary())
    writer = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
