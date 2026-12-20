"""Read-only checks of training logs and completed validation folders. No dispatch."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from first_six import BATCH, SAVES, cap_at, digest, lr_at, recipe
from frozen import table


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def windows(root):
    settings = read(root/"config.json")
    spec = settings["spec"]
    case = spec["case"]
    if spec != recipe(case):
        raise ValueError(root)
    start = settings["start"]
    prev = start
    block = []
    with (root/"steps.jsonl").open(encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            t = a["step"]
            if (t != prev+1 or a["cap"]!=cap_at(t,spec["cap"]) or
                    not math.isclose(a["lr"], lr_at(t), abs_tol=1e-14)
                    or a["count"]!=BATCH or a["lt"]+a["eq"]+a["gt"]!=BATCH
                    or not math.isfinite(a["loss"]+a["grad_preclip"])):
                raise ValueError(f"Unexpected log in {root} at step {t}")
            prev = t
            block.append(a)
            if t % 1000 == 0:
                peak = max(block, key=lambda row:row["grad_preclip"])
                yield dict(case=case, start=block[0]["step"], end=t, cap=a["cap"],
                           mean_loss=np.mean([row["loss"] for row in block]),
                           peak_grad=peak["grad_preclip"], peak_step=peak["step"],
                           clip_fraction=np.mean([row["clipped"] for row in block]),
                           correct=sum(row["correct"] for row in block), count=len(block)*BATCH)
                block.clear()
    if (root/"done.json").exists() and prev!=SAVES[-1]:
        raise ValueError("Truncated completed training log")


def verified(path):
    hashes = read(path/"done.json")
    if not {"manifest.json","clean.csv","paired.csv","budgets.csv","probes.csv"} <= hashes.keys():
        raise ValueError("Missing validation files")
    for name, checksum in hashes.items():
        if Path(name).name!=name or digest(path/name)!=checksum:
            raise ValueError(f"Validation hash mismatch: {name}")
    meta = read(path/"manifest.json")
    if meta["split"]!="validation" or meta["spec"]!=recipe(meta["spec"]["case"]):
        raise ValueError(path)
    return meta


def overlap(left, right, n, kind):
    """Same seed, same edit and round. Use common T=n across budget regimes."""
    filename=f"paired-{n}-{kind}.npz"
    with np.load(left/filename) as a, np.load(right/filename) as b:
        for key in ("modes","x","trace","edit","donor","donor_trace"):
            np.testing.assert_array_equal(a[key],b[key])
        truth = a["trace"][:,-1]
        ca,cb = [q["base"][n-1]==truth for q in (a,b)]
        for r in range(1,n):
            m=a[f"mask_{r}"]
            np.testing.assert_array_equal(m,b[f"mask_{r}"])
            # pred starts at round r. Include all shared trials, even if no readout flipped.
            ar,br = [q[f"pred_{r}"][[n-r,n+10-r]]==truth for q in (a,b)]
            for i,mode in enumerate(a["modes"]):
                ok=m[i].any(1)
                hurt_a=ok & ca & ~ar[0,i]
                hurt_b=ok & cb & ~br[0,i]
                both=hurt_a & hurt_b
                yield dict(n=n, donor=kind, r=r, mode=mode, total=len(ok), eligible=ok.sum(),
                           clean_both=(ok & ca & cb).sum(),
                           left_correct=(ok & ar[0,i]).sum(),right_correct=(ok & br[0,i]).sum(),
                           left_hurt=hurt_a.sum(), right_hurt=hurt_b.sum(), both_hurt=both.sum(),
                           left_back10=(both & ar[1,i]).sum(),right_back10=(both & br[1,i]).sum())


def compare(left, right):
    a,b=verified(left),verified(right)
    for key in ("step","frozen","diagnostics"):
        if a[key]!=b[key]:
            raise ValueError(f"Mismatch: {key}")
    if a["spec"]["seed"]!=b["spec"]["seed"]:
        raise ValueError("Use runs with the same seed")
    for n in sorted(set(a["options"]["detail_n"]) & set(b["options"]["detail_n"])):
        for kind in ("init","op"):
            for row in overlap(left,right,n,kind):
                yield dict(left=a["spec"]["case"], right=b["spec"]["case"], step=a["step"], **row)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["windows","compare"])
    p.add_argument("paths",nargs="+",type=Path)
    p.add_argument("--csv",type=Path,required=True)
    args=p.parse_args()
    if args.action=="compare":
        if len(args.paths)!=2:
            p.error("compare requires two validation directories")
        rows=compare(*args.paths)
    else:
        rows=(row for root in args.paths for row in windows(root))
    table(args.csv,rows)
