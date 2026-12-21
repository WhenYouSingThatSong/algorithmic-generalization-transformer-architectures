"""Read-only checks of training logs and completed validation folders. No dispatch."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from first_six import BATCH, SAVES, CASES, cap_at, digest, lr_at, recipe
from frozen import table


def expected_spec(case):
    if case in CASES:
        return recipe(case)
    from protocol import full_spec
    return full_spec(case)


def check_edits(spec, a):
    t = a["step"]
    if spec["hold"]:
        from protocol import holding
        if a["k"] != holding(spec,t):
            raise ValueError(f"Unexpected hold at {t}")
    elif a["k"] != 0:
        raise ValueError(f"Unexpected hold at {t}")
    edits = a["edits"]
    if spec["poisson"] is None:
        if a["budget"] is not None:
            raise ValueError(f"Unexpected random budget at {t}")
    elif not spec["clip"][0] <= a["budget"] <= spec["clip"][1]:
        raise ValueError(f"Invalid budget at {t}")
    if a["supervised"] != (1+a["k"])*BATCH or sum(a["length_counts"])!=BATCH:
        raise ValueError(f"Inconsistent sample counts at {t}")
    if len(edits)!=a["injected"] or len({e["row"] for e in edits})!=len(edits):
        raise ValueError(f"Duplicate or missing edit at {t}")
    if edits and (not spec["inject"] or t<spec["start_inject"]):
        raise ValueError(f"Early edit at {t}")
    for e in edits:
        n,d,r,end = e["n"],e["changed"],e["r"],e["t"]
        sites = e["sites"]
        if not (0<=e["row"]<BATCH and 2<=n<=a["cap"] and 0<=d<n
                and e["original"] != e["replacement"]
                and end==(a["budget"] or n) and 1<=r<end and e["remaining"]==end-r
                and e["candidates"]==n-d and e["eq"]==(n in sites)
                and len(e["delta"])==len(sites)==math.ceil((n-d)*spec["fraction"])
                and all(math.isfinite(v) and v>=0 for v in e["delta"])
                and sites==sorted(set(sites)) and all(d<j<=n for j in sites)):
            raise ValueError(f"Malformed edit at {t}")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def windows(root):
    settings = read(root/"config.json")
    spec = settings["spec"]
    case = spec["case"]
    if spec != expected_spec(case):
        raise ValueError(root)
    start = settings["start"]
    prev = start
    block = []
    with (root/"steps.jsonl").open(encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            t = a["step"]
            if case not in CASES:
                check_edits(spec,a)
            cap = cap_at(t,spec["cap"]) if spec.get("curriculum",True) else spec["cap"]
            if (t != prev+1 or a["cap"]!=cap or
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
                           correct=sum(row["correct"] for row in block), count=len(block)*BATCH,
                           injected=sum(row.get("injected",0) for row in block),
                           eq_edits=sum(e["eq"] for row in block for e in row.get("edits",[])),
                           replaced=sum(len(e["sites"]) for row in block for e in row.get("edits",[])),
                           candidates=sum(e["candidates"] for row in block for e in row.get("edits",[])))
                block.clear()
    if (root/"done.json").exists() and prev!=SAVES[-1]:
        raise ValueError("Truncated completed training log")


def verified(path):
    hashes = read(path/"done.json")
    if not {"manifest.json","clean.csv","budgets.csv"} <= hashes.keys():
        raise ValueError("Missing validation files")
    for name, checksum in hashes.items():
        if Path(name).name!=name or digest(path/name)!=checksum:
            raise ValueError(f"Validation hash mismatch: {name}")
    meta = read(path/"manifest.json")
    if meta["spec"]!=expected_spec(meta["spec"]["case"]):
        raise ValueError(path)
    if meta["split"]=="validation" and meta["spec"]["case"].startswith("F"):
        required={"paired.csv","probes.csv"}
        for n in meta["options"]["detail_n"]:
            required.update(f"paired-{n}-{kind}.npz" for kind in ("init","op"))
        if not required <= hashes.keys():
            raise ValueError("Incomplete paired validation")
    if any(f"clean-{n}.npz" not in hashes for n in meta["options"]["clean_n"]):
        raise ValueError("Missing raw predictions")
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
    if any(m["split"]!="validation" or not m["spec"]["case"].startswith("F") for m in (a,b)):
        raise ValueError("Intervention comparison requires two FSC validation runs")
    for key in ("step","frozen","diagnostics"):
        if a[key]!=b[key]:
            raise ValueError(f"Mismatch: {key}")
    if a["spec"]["seed"]!=b["spec"]["seed"]:
        raise ValueError("Use runs with the same seed")
    for n in sorted(set(a["options"]["detail_n"]) & set(b["options"]["detail_n"])):
        for kind in ("init","op"):
            for row in overlap(left,right,n,kind):
                yield dict(left=a["spec"]["case"], right=b["spec"]["case"], step=a["step"], **row)


def clean_pair(left,right):
    """Right-minus-left paired readouts. Never pool multiple rounds as extra questions."""
    a,b=verified(left),verified(right)
    if (a["split"] != b["split"] or a["step"] != b["step"] or
            a["spec"]["seed"] != b["spec"]["seed"] or
            a["spec"]["case"][0] != b["spec"]["case"][0]):
        raise ValueError("Use the same task, split, step and seed")
    lengths=sorted(set(a["options"]["clean_n"]) & set(b["options"]["clean_n"]))
    if not lengths:
        raise ValueError("No shared length")
    for n in lengths:
        with np.load(left/f"clean-{n}.npz") as x,np.load(right/f"clean-{n}.npz") as y:
            for key in ("tokens","trace"):
                np.testing.assert_array_equal(x[key],y[key])
            u,v=x["pred"],y["pred"]
            if u.shape != v.shape:
                raise ValueError("Unmatched rollout horizons")
            truth=x["trace"][:,-1]
            for i,(l,r) in enumerate(zip(u==truth,v==truth),1):
                yield dict(left=a["spec"]["case"],right=b["spec"]["case"],step=a["step"],
                           n=n,t=i,count=len(l),left_hits=int(l.sum()),right_hits=int(r.sum()),
                           gain=int((~l&r).sum()),loss=int((l&~r).sum()),
                           diff_pp=100*(r.mean()-l.mean()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["windows","compare","clean-pair"])
    p.add_argument("paths",nargs="+",type=Path)
    p.add_argument("--csv",type=Path,required=True)
    args=p.parse_args()
    if args.action in ("compare","clean-pair"):
        if len(args.paths)!=2:
            p.error("compare requires two validation directories")
        rows=(compare if args.action=="compare" else clean_pair)(*args.paths)
    else:
        rows=(row for root in args.paths for row in windows(root))
    table(args.csv,rows)
