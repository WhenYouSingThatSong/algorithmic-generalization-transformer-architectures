"""Read-only PLAN-016 audit. Run with python -B from PLAN-014/results-frozen-h100/.
Uses the original tmp/ cache and cases. Outputs CSV to stdout, no model loads.
"""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np

ROOT = Path("../../tmp")
CASES = ROOT / "plan014-frozen-h100-v1/cases"
SEEDS = (42, 1234, 7, 2024, 2025, 2026, 7777)


def check(condition, context):
    if not condition:
        raise ValueError(context)


def verify(path, digest):
    check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, path)


def rows(name):
    with open(name, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def graphs(split, spec):
    with np.load(ROOT / "plan014-stage1-wide-cache" / (split + ".npz")) as cache:
        meta = json.loads(str(cache["meta"]))
        data = {}
        digest = hashlib.sha256()
        for field in ("index", "neighbors", "weights", "distance", "parent_bits"):
            x = data[field] = cache[field]
            digest.update(str((field, x.dtype.str, x.shape)).encode())
            digest.update(memoryview(x).cast("B"))
    check(digest.hexdigest() == meta["payload_sha256"] == spec["payloads"][split], split)
    keys = rows(split + "-index.csv")
    check(len(keys) == len(data["index"]) == 500, split)
    for i, row in enumerate(keys):
        start, label, n, s, b, h = map(int, data["index"][i, :6])
        key = str(meta["seed_start"] + i)
        check([int(row[k]) for k in ("graph", "H", "source", "n", "b")] ==
              [int(key), h, s, n, b], key)
        u = data["neighbors"][start:start+n].astype(int)
        w = data["weights"][start:start+n].astype(int)
        d = data["distance"][label:label+(h+1)*n].astype(int).reshape(h+1, n)
        check(np.all(d[-1] >= 0), key)
        yield key, h, s, u, w, d


def incoming(bad, u):
    return (bad[:, u] & (u >= 0)).any(-1)


def decode(raw, h, s, u, w, d):
    n = len(u)
    check(raw.shape == (h + 100, n, 3), raw.shape)
    dist, reach = raw[:, :, 0].astype(int), raw[:, :, 1].astype(bool)
    dist[:, s], reach[:, s] = d[-1, s], True
    target = d[np.minimum(np.arange(1, h + 101), h)]
    ok = (reach == (target >= 0)) & (~reach | (dist == target))
    # Offset 0 is H. Input for the first transition is H, never H+1.
    post = ok[h-1:]
    prev = np.where(reach[h-1:-1], dist[h-1:-1], -1)
    src = prev[:, u]
    best = np.where((src >= 0) & (u >= 0), src + w, 10000).min(-1)
    one = incoming(~post[:-1], u)
    near = one | incoming(one, u)
    return post, ok[:h].all(0), dist[h:] - d[-1], reach[h:], near, best


def collect(count, data, c_raw, d_raw):
    key, h, s, u, w, d = data
    ix = np.arange(len(u)) != s
    outs = [decode(raw, h, s, u, w, d) for raw in (c_raw, d_raw)]
    c, z = (out[0] for out in outs)
    both = ix & c[0] & z[0]
    at_risk = (c & z).cumprod(0, dtype=bool)[:-1] & ix
    clean = ~(outs[0][4] | outs[1][4])
    count["N"] += ix.sum()
    count["both"] += both.sum()
    count["safe"] += (both & c.all(0) & z.all(0)).sum()
    count["tie_break"] += (at_risk & ~c[1:] & ~z[1:]).sum()
    count["clean_steps"] += (at_risk & clean).sum()
    count["exposed_steps"] += (at_risk & ~clean).sum()
    for tag, out, other in (("C", outs[0], z), ("D", outs[1], c)):
        ok, _, err, reach, near, best = out
        def add(name, mask):
            count[tag + "_" + name] += int(mask.sum())
        add("H", ix & ok[0])
        add("end", ix & ok[-1])
        add("held", both & ok.all(0))
        add("returned_end", both & ~ok.all(0) & ok[-1])
        add("end_bad", both & ~ok[-1])
        add("end_bad_other_held", both & ~ok[-1] & other.all(0))
        add("sole_held", both & ok.all(0) & ~other.all(0))
        add("goodH_lost_end", ix & ok[0] & ~ok[-1])
        add("badH_ever", ix & ~ok[0] & ok[1:].any(0))
        add("badH_final", ix & ~ok[0] & ok[-1])
        # Each node contributes at most once. Label indicates who broke first.
        fail = at_risk & ~ok[1:] & other[1:]
        add("first", fail)
        add("first_other_held", fail & other.all(0))
        add("first_self_clean", fail & ~near)
        add("first_clean", fail & clean)
        add("first_both_through", fail & outs[1][1] & outs[0][1])
        add("first_early5", fail[:5])
        add("first_high", fail & reach & (err > 0))
        add("first_low", fail & reach & (err < 0))
        add("first_miss", fail & ~reach)
        add("first_one", fail & reach & (np.abs(err) == 1))
        add("first_oracle_bad", fail & (best != d[-1]))
        add("first_oracle_match", fail & (best == np.where(reach, err + d[-1], 10000)))
        add("first_clean_high", fail & clean & reach & (err > 0))
        add("first_clean_low", fail & clean & reach & (err < 0))
        add("first_clean_one", fail & clean & reach & (np.abs(err) == 1))
        add("first_clean_other_held", fail & clean & other.all(0))
        add("first_exposed", fail & ~clean)
        other_near = outs[1 if tag == "C" else 0][4]
        add("first_own_only", fail & near & ~other_near)
        add("first_both_exposed", fail & near & other_near)
        add("first_minus1", fail & reach & (err == -1))
        add("first_plus1", fail & reach & (err == 1))
        add("first_clean_minus1", fail & clean & reach & (err == -1))
        add("first_clean_plus1", fail & clean & reach & (err == 1))
        add("first_clean_through", fail & clean & outs[0][1] & outs[1][1])
        # One-step operator would lower an otherwise correct target, by exactly 1.
        risk_down = at_risk & (best == d[-1]-1)
        add("down_risk", risk_down)
        add("down_follow", risk_down & reach & (err == -1))
        add("down_hold", risk_down & ok[1:])
        matched_down = risk_down & (outs[1 if tag == "C" else 0][5] == d[-1]-1)
        add("matched_down", matched_down)
        add("matched_down_hold", matched_down & ok[1:])
        # One event per node, additionally matching all incoming hard fields.
        same_inputs = ~incoming((outs[0][0][:-1] != outs[1][0][:-1]) |
            ((c_raw[h-1:-1, :, 0] != d_raw[h-1:-1, :, 0]) &
             (np.arange(len(u)) != s)) |
            ((c_raw[h-1:-1, :, 1] != d_raw[h-1:-1, :, 1]) &
             (np.arange(len(u)) != s)), u)
        common = matched_down & same_inputs
        first_common = common & (common.cumsum(axis=0) == 1)
        add("once_down", first_common)
        add("once_down_hold", first_common & ok[1:])
        add("once_down_copy", first_common & reach & (err == -1))
        # The same target may stay at risk on multiple rounds.
        risk_up = at_risk & (best == d[-1]+1)
        add("up_risk", risk_up)
        add("up_hold", risk_up & ok[1:])
        add("up_match", risk_up & reach & (err == 1))
        matched_up = risk_up & (outs[1 if tag == "C" else 0][5] == d[-1]+1)
        add("matched_up", matched_up)
        add("matched_up_hold", matched_up & ok[1:])
        # Snapshot over the exact subset that remained correct in both until H.
        prev_clean = outs[0][1] & outs[1][1] & ix
        add("through_end", prev_clean & ok[-1])
        add("through_N", prev_clean)


def audit(split, seed, examples, files, points, pairs):
    paths = []
    for arm in ("C", "D"):
        name = f"{arm}-{seed}-{split}/FR.npz"
        verify(CASES / name, files[name])
        paths.append(CASES / name)
    total = Counter()
    with np.load(paths[0]) as left, np.load(paths[1]) as right:
        check(set(left.files) == set(right.files) == {e[0] for e in examples}, paths)
        for e in examples:
            collect(total, e, left[e[0]], right[e[0]])
    ref = pairs[seed, split]
    check(total["both"] == int(ref["n"]), ref)
    for tag, side in (("C", "left"), ("D", "right")):
        at = lambda k: total[tag + "_" + k]
        check(at("held") == int(ref[side+"_held"]), ref)
        check(at("held")+at("returned_end") == int(ref[side+"_final"]), ref)
        check(at("first") == at("first_clean")+at("first_exposed") ==
              at("first_high")+at("first_low")+at("first_miss"), tag)
        check(at("first_exposed") == at("first_own_only")+at("first_both_exposed") +
              at("first_self_clean")-at("first_clean"), tag)
        check(at("end") == at("H") + at("badH_final") -
              at("goodH_lost_end"), tag)
        check(at("once_down") == total["D_once_down"] == total["C_once_down"], tag)
        for step, name in ((0, "H"), (100, "end")):
            point = points[seed, split, tag, step]
            check(total["N"] == int(point["nodes"]) and
                  at(name) == int(point["correct"]) == int(point["distance"]), point)
    check(total["safe"] + total["tie_break"] + total["D_first"] + total["C_first"]
          == total["both"], (split, seed))
    return dict(split=split, seed=seed, **total)


def main():
    manifest = json.loads(Path("manifest.json").read_text())["files"]
    for name in ("spec.json", "cases-done.json", "paired.csv", "points.csv",
                 "sparse-index.csv", "depth20-index.csv"):
        verify(Path(name), manifest[name])
    spec = json.loads(Path("spec.json").read_text())
    receipt = json.loads(Path("cases-done.json").read_text())
    verify(Path("spec.json"), receipt["spec"])
    points = {(int(r["seed"]), r["split"], r["case"], int(r["offset"])):r
              for r in rows("points.csv") if r["mode"] == "FR"}
    pairs = {(int(r["seed"]), r["split"]):r for r in rows("paired.csv")
             if r["left"] == "C" and r["right"] == "D" and
             r["offset"] == "100" and r["group"] == "both_ok"}
    results = []
    for split in ("sparse", "depth20"):
        examples = list(graphs(split, spec))
        for seed in SEEDS:
            results.append(audit(split, seed, examples, receipt["files"], points, pairs))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    main()
