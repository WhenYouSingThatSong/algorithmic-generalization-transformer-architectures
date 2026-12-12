"""Dry audit using only the training split. No optimization, no checkpoint reads."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import csv
import gzip
import json
from pathlib import Path
from random import Random

from stage1_data import CachedGraphs
from stage2_sites import exact_effect, sample


def audit(cache, out, count=20000):
    data = CachedGraphs(cache, "train", wide=True)
    if not 0 < count <= len(data):
        raise ValueError("Invalid training sample size")
    out.mkdir(parents=True, exist_ok=False)
    rows = defaultdict(Counter)
    rng = Random("plan014-s2-d01-structural")
    with gzip.open(out/"cases.csv.gz","wt",encoding="utf8",newline="") as f:
        writer = None
        for start in range(0,count,32):
            batch = data[start:min(count,start+32)]
            T = max(ex.depth for ex in batch) + rng.randint(2,6)
            for ex in batch:
                s = sample(ex.distance,ex.source,T,rng)
                if s is None:
                    continue
                effects = list(exact_effect(ex,s,T))
                c = dict(n=1, next_target=effects[0]["target"], next_spread=int(effects[0]["downstream"]>0),
                         spread=int(any(x["downstream"] for x in effects)), end=int(effects[-1]["distance"]>0),
                         **{k:sum(x[k] for x in effects) for k in ("eligible","distance","reach","parents")})
                for key in ("all",f"{s.phase}/{s.delta:+}"):
                    rows[key].update(c)
                row = dict(graph=ex.seed,H=ex.depth,T=T,**asdict(s),**c)
                if writer is None:
                    writer = csv.DictWriter(f,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
    result = dict(split="train", attempted=count, sha256=data.meta["payload_sha256"],
                  seed="plan014-s2-d01-structural", groups=dict(sorted(rows.items())))
    (out/"audit.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(result["groups"]["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    audit(a.cache,a.out)
