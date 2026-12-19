"""PLAN-015 phase 1. Run with python -B from the archived project root.
Reads regular C only, never imports model code. Outputs named CSV sections to stdout.
"""
import csv
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def emit(name, rows):
    print("@@", name)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def calc(wrong, final, nxt=None):
    # Follow G.4 on a specified sequence of pre-final labels. Never use last
    # label as first error. A hit followed by a relapse fails strict persistence.
    count, width = wrong.shape
    assert width >= 2
    a = np.arange(width)
    first = np.where(wrong, a, width).min(1)
    err = first < width - 1
    back = np.where((~wrong) & (a > first[:, None]), a, width).min(1)
    any_back = err & (back < width)
    stays = any_back & ~(wrong & (a > back[:, None])).any(1)
    late = err & (first >= 3)
    total = lambda mask: int(mask.sum())
    ans = dict(N=count, first=total(err), first_r1=total(err & (first == 0)),
               any_return=total(any_back), sustained=total(stays),
               sustained3=total(stays & (back <= width-3)),
               final_after=total(err & final), final_all=total(final),
               first_after3=total(late), return_after3=total(any_back & late),
               sustained_after3=total(stays & late), final_after3=total(final & late))
    if nxt is not None:
        ans.update(nxt(err, first))
    return ans

def node_history(ok):
    # First row is an anchor (H or DAG due time); last row is window end.
    assert ok.shape[0] >= 3
    good=ok[0]
    dropped=good & ~ok.all(0)
    restored=(~good)&ok.any(0)
    relapse=restored & (np.maximum.accumulate(ok,axis=0)&~ok).any(0)
    fixed_first=(~good)&ok[1]
    return Counter(nodes=len(good),initial=good.sum(),held=(good & ~dropped).sum(),
                   lost=dropped.sum(),lost_end_wrong=(good & ~ok[-1]).sum(),
                   initial_wrong=(~good).sum(),ever_restored=restored.sum(),
                   restored_next=fixed_first.sum(),relapse=relapse.sum(),
                   restored_end=((~good)&ok[-1]).sum(),end=ok[-1].sum(),
                   correct_to_wrong=(ok[:-1]&~ok[1:]).sum(),
                   wrong_to_correct=(~ok[:-1]&ok[1:]).sum())


def dag():
    rows=[]
    d=Path("PLAN-008/EXPERIMENT-072")
    hashes={r[0]:r[3] for r in csv.reader((d/"files.tsv").read_text().splitlines(),delimiter="\t")}
    for seed in (42,1234,2026):
        name=f"results/formal/C_s{seed}.json.gz"
        assert sha(d/name)==hashes[name]
        with gzip.open(d/name,"rt") as f:
            graphs=json.load(f)["graphs"]
        assert len(graphs)==72
        by=defaultdict(Counter)
        for graph in graphs:
            nodes=graph["nodes"]
            y=np.array([j["truth"] for j in nodes])
            p=np.array(graph["clean"])
            assert p.shape==(24,len(y))
            ok=p==y
            due=np.array([j["depth"]+1 for j in nodes])
            assert max(due)==5
            c=by[graph["size"],graph["order"]]
            c.update(node_history(ok[4:]))
            valid5=(p[4]>=0)&(p[4]<23)
            c["wrong_integer5"]+=int((~ok[4]&valid5).sum())
            c["other_token5"]+=int((~valid5).sum())
            c["graphs"]+=1
            c["all_at5"]+=int(ok[4].all())
            c["all_at24"]+=int(ok[-1].all())
            for node,item in enumerate(nodes):
                # The graph's other summands need to be correct for single-parent attribution.
                for parent in item["parents"]:
                    for t in range(max(due[node],due[parent])-1,23):
                        if not ok[t,node] or not all(ok[t,i] for i in item["parents"] if i!=parent):
                            continue
                        if ok[t,parent]:
                            c["all_right_edges"]+=1
                            c["all_right_lost"]+=int(not ok[t+1,node])
                        elif 0<=p[t,parent]<23:
                            c["one_wrong_edges"]+=1
                            c["one_wrong_lost"]+=int(not ok[t+1,node])
                            implied=(y[node]+p[t,parent]-y[parent])%23
                            c["one_wrong_matches"]+=int(p[t+1,node]==implied)
        for (n,order),c in sorted(by.items()):
            assert c["graphs"]==12
            rows.append(dict(seed=seed,size=n,order=order,**c))
    fields=sorted({k for row in rows for k in row})
    emit("dag_wide",[{k:r.get(k,0) for k in fields} for r in rows])
    # Recount original natural transitions, excluding any replay, donor or treatment.
    rows=[]
    for seed in (42,1234):
        folder=Path(f"tmp/analysis/original-c-recovery-v1/formal/C_s{seed}")
        stats=Counter()
        for file in sorted(folder.glob("*.json.gz")):
            with gzip.open(file,"rt") as stream:
                g=json.load(stream)
            events=g["natural"]
            stats["graphs"]+=1
            stats["graphs_with_event"]+=int(bool(events))
            stats["eligible"]+=g["natural_opportunities"]
            stats["node_events"]+=len({(e["t"],e["u"]) for e in events})
            for e in events:
                if e["q"] is None: continue
                stats["child_edges"]+=1
                if e["identity_ok"] and e["others_correct"]:
                    stats["isolated"]+=1
                    stats["matches_implied"]+=int(e["expected"]==e["observed_child"])
        assert stats["graphs"]==192
        rows.append(dict(seed=seed,**stats))
    emit("dag_natural",rows)


def bellman():
    root=Path("tmp/plan014-frozen-h100-v1")
    spec=read(root/"spec.json")
    rows=[]
    for split in ("test_id","depth20","sparse"):
        with np.load(f"tmp/plan014-stage1-wide-cache/{split}.npz") as f:
            meta=json.loads(str(f["meta"]))
            digest=hashlib.sha256()
            for key in ("index","neighbors","weights","distance","parent_bits"):
                a=f[key]
                digest.update(str((key,a.dtype.str,a.shape)).encode())
                digest.update(memoryview(a).cast("B"))
            assert digest.hexdigest()==meta["payload_sha256"]==spec["payloads"][split]
            graphs=f["index"]
            dist=f["distance"]
        for seed in spec["seed_order"]:
            folder=root/f"cases/C-{seed}-{split}"
            info=read(folder/"done.json")
            assert sha(root/"spec.json")==info["spec"]
            for name in ("FR.npz","rounds.csv","graphs.csv"):
                assert sha(folder/name)==info["files"][name]
            with (folder/"rounds.csv").open() as fh:
                ref=[z for z in csv.DictReader(fh) if z["mode"]=="FR"]
            c=Counter()
            curve=np.zeros(101,dtype=int)
            with np.load(folder/"FR.npz") as z:
                assert len(z.files)==len(graphs)==500
                for i,row in enumerate(graphs):
                    _,start,n,src,b,h=map(int,row[:6])
                    y=dist[start:start+n*(h+1)].reshape(h+1,n)[1:]
                    p=z[str(meta["seed_start"]+i)]
                    assert p.shape==(h+100,n,3)
                    valid=np.arange(n)!=src
                    # Encode unreachable separately; ignore distance there.
                    out=np.where(p[:,:,1]>0,p[:,:,0].astype(int),-1)[:,valid]
                    truth=y[:,valid]
                    post=out[h-1:]==truth[-1]
                    c.update(node_history(post))
                    # Full post-H window, count only the first new loss per initially correct node.
                    seen=post[0].copy()
                    for t in range(1,101):
                        new=seen & ~post[t]
                        if new.any():
                            c["first_losses"]+=int(new.sum())
                            if t>=3 and t<=97:
                                c["loss_room"]+=int(new.sum())
                                c["next3"]+=int((new & post[t+1:t+4].all(0)).sum())
                                c["back_later"]+=int((new & post[t+1:].any(0)).sum())
                                c["end_after_loss"]+=int((new & post[-1]).sum())
                        seen &= post[t]
                    curve+=post.sum(1)
                    good=out[:h]==truth
                    c["graphs"]+=1
                    c["wrong_to_H"]+=(~good).sum()
                    c["obs_to_H"]+=good.size
                    c["early_perfect_then_lost"]+=int(good.all() and not post.all())
                    c["early_perfect"]+=int(good.all())
                    c["early_perfect_end_bad"]+=int(good.all() and not post[-1].all())
                    matched=~good[:-1]&good[1:]
                    c["back_to_H"]+=matched.sum()
                    c["unchanged_at_return"]+=(matched & (out[1:h]==out[:h-1])).sum()
            assert all(curve[int(a["offset"])]==int(a["correct"]) for a in ref) and len(ref)==101
            assert c["initial"]+c["wrong_to_correct"]-c["correct_to_wrong"]==c["end"]
            assert c["lost"]==c["first_losses"]
            for field in ("first_losses","loss_room","next3","back_later","end_after_loss"):
                c[field]+=0
            rows.append(dict(split=split,seed=seed,**c,weight=spec["pins"][f"C-{seed}"]["weight"]))
    assert len(rows)==21
    emit("bellman",rows)


if __name__=="__main__":
    dag()
    bellman()
