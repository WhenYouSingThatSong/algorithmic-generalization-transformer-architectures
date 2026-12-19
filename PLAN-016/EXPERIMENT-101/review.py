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



import gzip
from contextlib import ExitStack
from collections import defaultdict
from itertools import groupby

arms = ("A","C0","C","D")
splits = ("sparse","depth20","test_id")
manifest = json.loads(Path("manifest.json").read_text())["files"]
old = Path("../results-s2-d01")
s2 = json.loads((old / "manifest.json").read_text())
for f in ("cases-done.json","spec.json","points.csv","paired.csv",*(s+"-index.csv" for s in splits)):
    verify(Path(f),manifest[f])
receipt = json.loads(Path("cases-done.json").read_text())
verify(Path("spec.json"),receipt["spec"])
spec = json.loads(Path("spec.json").read_text())


def gz(name):
    verify(Path(name), manifest[name])
    with gzip.open(name,"rt") as file:
        yield from csv.DictReader(file)


def emit(data):
    data = list(data)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(data[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)

def natural(split,seed,examples,points):
    with ExitStack() as stack:
        db = {}
        totals = {a:Counter() for a in arms}
        for a in arms:
            key = f"{a}-{seed}-{split}/FR.npz"
            verify(CASES/key, receipt["files"][key])
            db[a] = stack.enter_context(np.load(CASES/key))
            check(len(db[a].files) == 500,key)
        for graph,h,s,u,w,d in examples:
            ix = np.arange(len(u)) != s
            target = d[np.minimum(np.arange(1,h+101),h)]
            preds,oks,local = {},{},{}
            for a in arms:
                raw = db[a][graph]
                check(raw.shape == (h+100,len(u),3),graph)
                pred = np.where(raw[:,:,1],raw[:,:,0].astype(int),-1)
                pred[:,s] = d[0,s]
                preds[a] = pred
                ok = oks[a] = pred == target
                bad = np.vstack([np.zeros_like(ix), ~ok[:h-1]])
                nb = incoming(bad,u)
                local[a] = ~(bad | nb | incoming(nb,u))
            shared = np.logical_and.reduce([oks[a][h-1] for a in arms]) & ix
            pair = oks["C"][h-1] & oks["D"][h-1] & ix
            common = np.logical_and.reduce(list(local.values())) & ix
            drop = d[:-1] - d[1:]
            revise = (drop>0) & (d[1:]>=0) & ix
            choose = common & revise
            for a in arms:
                t = totals[a]
                post = oks[a][h-1:]
                v = preds[a][h-1:]
                keep = post.all(0)
                end = post[-1]
                t.update(N=ix.sum(),H=(post[0]&ix).sum(),final=(end&ix).sum(),
                         shared=shared.sum(),held=(shared&keep).sum(),
                         last=(shared&end).sum(),returned=(shared&~keep&end).sum(),
                         pair=pair.sum(),pair_hold=(pair&keep).sum(),
                         pair_end=(pair&end).sum(),
                         good_graphs=int(shared.sum()==ix.sum()),
                         lost_graphs=int(shared.sum()==ix.sum() and not keep.all()),
                         end_lost_graphs=int(shared.sum()==ix.sum() and not end.all()))
                # Last 32 discrete decisions, matching history.csv.gz (no velocity tolerance).
                constant = ix & (v[-32:]==v[-1]).all(0)
                wrong = ix & ~end
                frozen = constant & wrong
                t.update(constant=constant.sum(),fixed_wrong=frozen.sum(),
                         shared_fixed_wrong=(shared & frozen).sum(),
                         fixed_low=(frozen & (v[-1]<d[-1]) & (v[-1]>=0)).sum(),
                         fixed_high=(frozen & (v[-1]>d[-1])).sum(),
                         fixed_plus1=(frozen & (v[-1]==d[-1]+1)).sum(),
                         fixed_minus1=(frozen & (v[-1]==d[-1]-1)).sum(),
                         moving_wrong=(wrong & ~constant).sum(),
                         always_wrong=(ix & ~post.any(0)).sum())
                # One sample per originally correct node. Observe ten more updates when possible.
                exposed = ~keep & shared
                first = (~post).argmax(0)
                i = np.flatnonzero(exposed)
                err = v[first[i],i]-d[-1,i]
                obs = np.flatnonzero(exposed & (first<=90))
                follow = post[first[obs,None]+np.arange(1,11),obs[:,None]]
                t.update(broken=len(i),minus1=(err==-1).sum(),plus1=(err==1).sum(),
                         by5=(exposed & (first<=5)).sum(),obs10=len(obs),
                         back10=follow.any(1).sum(),correct10=follow[:,-1].sum(),
                         last5=follow[:,-5:].all(1).sum())
                for name,mask in (("rev",revise),("clean",choose),("unit",choose & (drop==1)),
                                  ("early",choose & (np.arange(h)[:,None]<8)),
                                  ("late",choose & (np.arange(h)[:,None]>=8))):
                    result = preds[a][:h]
                    t[name] += mask.sum()
                    t[name+"_hit"] += (mask & oks[a][:h]).sum()
                    t[name+"_old"] += (mask & (result==d[:-1])).sum()
                # Same graph outcomes, comparing D to each reference, using all non-source nodes.
                diff = int((oks["D"][-1]&ix).sum())-int((end&ix).sum())
                t.update(D_wins=int(diff>0),D_ties=int(diff==0),D_loses=int(diff<0),
                         graph_gap=diff/int(ix.sum()))
        for a,t in totals.items():
            for j,field in [(0,"H"),(100,"final")]:
                ref = points[split,seed,a,j]
                check(int(ref["nodes"])==t["N"] and int(ref["correct"])==t[field],ref)
            check(t["held"]+t["broken"]==t["shared"] and t["D_wins"]+t["D_loses"]+t["D_ties"]==500,t)
            if a in ("C","D"):
                check(t["pair_hold"]<=t["pair"],t)
            yield dict(split=split,seed=seed,arm=a,**t)


def panel(split):
    pts = {(r["split"],int(r["seed"]),r["case"],int(r["offset"])):r
           for r in rows("points.csv") if r["mode"]=="FR"}
    examples = list(graphs(split,spec))
    for seed in SEEDS:
        yield from natural(split,seed,examples,pts)

def s2rows(seed,arm,name):
    rel = f"seed-{seed}/{arm}/{name}"
    path = old/rel
    verify(path,s2[rel])
    if name.endswith(".gz"):
        with gzip.open(path,"rt") as f:
            return list(csv.DictReader(f))
    return rows(path)


def hard():
    for seed in SEEDS:
        data = {}
        for arm in arms:
            if arm in ("C","D"):
                items = s2rows(seed,arm,"injection-cases.csv.gz")
            else:
                folder = (ROOT/"plan014-followup/frozen"/f"{arm}-cls-s{seed}"
                          if seed in (42,1234) else ROOT/"plan014-extra-frozen-full"/f"clean-{arm}-cls-s{seed}")
                rec = json.loads((folder/"done.json").read_text())
                cp = rec["checkpoint"]
                check((cp["cell"],cp["seed"],cp["epoch"])==(arm+"-cls",seed,10),cp)
                f = "injection-cases.csv"
                key, = [obj[f] for obj in rec.values() if isinstance(obj,dict) and f in obj]
                verify(folder/f,key)
                items = rows(folder/f)
            fields = [r for r in items if r["mode"]=="fields"]
            cols = ("split","delta","graph_seed","node","H","base","window","true_final","injected_distance")
            idx = {tuple(r[k] for k in cols):r for r in fields}
            check(len(idx)==len(fields)>0,(arm,seed))
            data[arm] = idx
        common = set.intersection(*(set(db) for db in data.values()))
        check(all(len(db)==len(common) for db in data.values()),(len(common),[len(db) for db in data.values()]))
        for (split,delta),part in groupby(sorted(common),key=lambda k:k[:2]):
            keys = list(part)
            selected = [k for k in keys if all(all(int(db[k][f]) for f in
                        ("initial_node_ok","fields_changed","clean_next_node")) for db in data.values())]
            for a,db in data.items():
                t = Counter()
                for k in selected:
                    r = db[k]
                    t.update(hit=int(r["next_node"]),end=int(r["end_node"]),
                             other=int(r["downstream_total"]),exposed=int(int(r["downstream_total"])>0),
                             both=int(int(r["next_node"]) and not int(r["downstream_total"])))
                yield dict(split=split,seed=seed,delta=delta,arm=a,sites=len(keys),n=len(selected),**t)


def transfer(split):
    for seed in SEEDS:
        table = {}
        for arm in ("C","D"):
            records = [r for r in s2rows(seed,arm,"soft-probes.csv.gz") if r["split"]==split]
            table[arm] = {(r["mode"],r["graph"]):r for r in records}
            check(len(records)==len(table[arm]),seed)
        check(table["C"].keys()==table["D"].keys(),seed)
        for mode,part in groupby(sorted(table["D"]),key=lambda k:k[0]):
            keys = list(part)
            stats = defaultdict(Counter)
            for k in keys:
                c,d = table["C"][k],table["D"][k]
                check(all(c[f]==d[f] for f in ("t","H","node","edge","oracle_changes","targets","delta")),k)
                matched = all(int(r["initial_ok"]) and int(r["clean_next_ok"]) and
                              r["assigned"]==r["oracle_changes"] and int(r["changed"]) for r in (c,d))
                for arm,r in (("C",c),("D",d)):
                    extra = list(map(int,r["new_by_round"].split()))
                    check(len(extra)==30 and sum(extra)==int(r["new_outside"]),k)
                    for subset in (("all","matched") if matched else ("all",)):
                        stats[arm,subset].update(n=1,hit=int(r["next_ok"]),end=int(r["end_ok"]),
                            clean_next=int(r["clean_next_ok"]),clean_end=int(r["clean_end_ok"]),
                            ever=int(any(extra)),first=int(extra[0]>0),amount=sum(extra),
                            early=sum(extra[:5]),late=sum(extra[5:]),block=int(r["block"]))
            for (arm,subset),t in stats.items():
                yield dict(split=split,seed=seed,mode=mode,arm=arm,subset=subset,**t)

def branch(split):
    for r in gz("branches.csv.gz"):
        if r["split"]!=split or r["window"] not in ("1","20"):
            continue
        if r["anchor"]=="moving":
            if r["zone"]!="target":
                continue
        elif r["delta"]!="0" or r["zone"]!="all":
            continue
        yield {k:r[k] for k in ("case","seed","anchor","mode","window","n","clean","hits","rescued","harmed")}


def base():
    tab = defaultdict(Counter)
    for r in gz("zero_base.csv.gz"):
        if r["offset"] in ("0","50"):
            b = int(r["b"])
            for group in ("all", "b0_39" if b<40 else ("b40_79" if b<80 else "b80_115")):
                t=tab[r["case"],r["seed"],r["split"],r["offset"],group]
                t.update({f:int(r[f]) for f in ("n","original","shifted","rescued","harmed")})
                t["graphs"] += 1
    for (a,seed,split,k,g),t in tab.items():
        check(t["original"]+t["rescued"]-t["harmed"]==t["shifted"],t)
        yield dict(arm=a,seed=seed,split=split,k=k,group=g,**t)


def features(split):
    for r in gz("signals.csv.gz"):
        if (r["case"] not in ("C","D") or r["mode"]!="FR" or r["split"]!=split or
            r["axis"]!="extra" or r["group"]!="all" or int(r["t"]) not in (0,10,50,100)):
            continue
        n = float(r["n"])
        values = {f:round(float(r[f])/n,7) for f in
                  ("entropy","margin","h_norm","h_step","h_cos","gate","code_change","ln_step")}
        for layer in (1,2):
            for edge in ("self","best"):
                avg=sum(float(r[f"{edge}_L{layer}_{i}"]) for i in range(4))/(4*n)
                values[f"{edge}{layer}"]=round(avg,7)
        yield dict(arm=r["case"],seed=r["seed"],offset=r["t"],n=int(n),**values)


def hidden():
    for r in gz("hidden.csv.gz"):
        yield dict(arm=r["case"],seed=r["seed"],split=r["split"],test="ablate",variant=r["mode"],
                   anchor="all",n=r["n"],hits=r["hits"],before="")
    for seed in SEEDS:
        for a in ("C","D"):
            for r in s2rows(seed,a,"hidden-ablation.csv"):
                if r["scope"]=="all":
                    yield dict(arm=a,seed=seed,split=r["split"],test="ablate",variant=r["mode"],
                               anchor="all",n=r["node_rounds"],hits=r["distance_hits"],before="")
            for file in ("delay","swap","single-swap"):
                for r in s2rows(seed,a,"hidden-"+file+".csv"):
                    if file=="delay":
                        if r["round"] not in ("H","H+50","H+1","t20","t8"):
                            continue
                        variant,anchor = r["delay"],r["round"]
                    else:
                        if r["mode"]!="FR" or "50" not in (r["receiver_extra"],r["donor_extra"]):
                            continue
                        variant,anchor = r["donor_extra"],r["receiver_extra"]
                    yield dict(arm=a,seed=seed,split=r["split"],test=file,variant=variant,
                               anchor=anchor,n=r["reachable"],hits=r["changed_hits"],before=r["native_hits"])

def pulse(split):
    """Original 100 graphs. At H+50, compare identity to a one-time state replacement."""
    examples = list(graphs(split,spec))[:100]
    ref = {(int(r["seed"]),r["case"],r["mode"],int(r["window"])):r
           for r in branch(split) if r["anchor"]=="50"}
    for seed in SEEDS:
        for arm in ("C","D"):
            name = f"{arm}-{seed}-{split}/interventions.npz"
            verify(CASES/name,receipt["files"][name])
            stats = defaultdict(Counter)
            with np.load(CASES/name) as data:
                for key,h,s,u,w,d in examples:
                    ix = np.arange(len(u))!=s
                    def hit(label):
                        pred = data[key+"_50_"+label]
                        check(pred.shape==(20,len(u),3),key)
                        return ((pred[:,:,0]==d[-1]) & (pred[:,:,1]==1))[:,ix]
                    orig = hit("identity")
                    for label in ("truth_fr","truth_tf","fr_tf","hard_distance","zero","shuffle"):
                        alt = hit(label)
                        saved = alt[0]&~orig[0]
                        damaged = ~alt[0]&orig[0]
                        t = stats[label]
                        t.update(n=int(ix.sum()),base1=orig[0].sum(),base20=orig[-1].sum(),
                                 post1=alt[0].sum(),post20=alt[-1].sum(),
                                 save1=saved.sum(),harm1=damaged.sum(),
                                 save20=(alt[-1]&~orig[-1]).sum(),harm20=(~alt[-1]&orig[-1]).sum(),
                                 saved_held=(saved & alt.all(0)).sum(),
                                 saved_alt_end=(saved & alt[-1]).sum(),
                                 saved_clean_end=(saved & orig[-1]).sum(),
                                 saved_adv_end=(saved & alt[-1] & ~orig[-1]).sum(),
                                 saved_loss_end=(saved & ~alt[-1] & orig[-1]).sum())
            for label,t in stats.items():
                for w in (1,20):
                    r=ref[seed,arm,label,w]
                    for metric,field in (("base","clean"),("post","hits"),("save","rescued"),("harm","harmed")):
                        check(t[metric+str(w)]==int(r[field]),r)
                yield dict(split=split,seed=seed,arm=arm,mode=label,**t)


def dynamics():
    periods = defaultdict(Counter)
    for r in gz("state_period.csv.gz"):
        if r["mode"]=="FR" and r["case"] in arms:
            periods[r["case"],r["seed"],r["split"]].update(graphs=1,exact=int(int(r["period"])>0))
    for r in gz("history.csv.gz"):
        if r["mode"]=="FR" and r["case"] in arms:
            info = periods[r["case"],r["seed"],r["split"]]
            n = int(r["H_ok"])+int(r["H_bad"])
            cycling = sum(int(r[f"period{j}"]) for j in range(2,9))
            check(n==int(r["period0"])+int(r["period1"])+cycling and info["graphs"]==500,r)
            yield dict(arm=r["case"],seed=r["seed"],split=r["split"],n=n,
                       constant=r["period1"],cycle=cycling,other=r["period0"],
                       exact_graphs=info["exact"],through=r["through_H"],lost=r["through_H_lost"],
                       ever_fixed=r["ever_fixed"],relapsed=r["ever_relapsed"])

def combined(fn):
    for split in splits:
        for row in fn(split):
            yield dict(split=split,**row)


def leading():
    for row in combined(branch):
        if row['anchor']=='moving' or (row['anchor']=='0' and row['mode'] in ('truth_fr','fr_tf')):
            yield row


if __name__ == "__main__":
    # Example: python -B path/to/review.py natural > natural.csv
    commands = dict(natural=lambda: (r for s in splits for r in panel(s)),
                    dynamics=dynamics, hard=hard, transfer=lambda: (r for s in splits for r in transfer(s)),
                    pulses=lambda: (r for s in splits for r in pulse(s)), features=lambda: combined(features),
                    base=base, hidden=hidden, branches=leading)
    if len(sys.argv)!=2 or sys.argv[1] not in commands:
        raise SystemExit("Select a table: " + ", ".join(commands))
    emit(commands[sys.argv[1]]())
