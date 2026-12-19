"""Summarize existing evaluation CSVs only. First argument is run dir, second is counts / receipts."""
import csv,json,sys,hashlib,statistics as S
from pathlib import Path
SEEDS=(42,1234,7,2024,2025,2026,7777)
SPLITS={"sparse":11230,"depth20":46618,"test_id":11032}
K=(0,5,20,50,100)
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def extract(root,arms,part):
    for sd in arms:
        ack=read(root/f"pair-{sd}.json")
        assert ack["pass_pair"] and ack["steps"]==6250 and ack["seed"]==sd
        for a in ("D2","D3"):
            d=root/"runs"/f"{a}-short-{sd}"
            tr,ev=[read(d/(name+".json")) for name in ("trained","evaluated")]
            assert tr["seed"]==sd and tr["arm"]==a and tr["hold"]=="short"
            assert tr["hashes"]["last.pt"]==ev["checkpoint"]==sha(d/"last.pt")
            assert all(sha(d/f)==v for f,v in tr["hashes"].items())
            assert len(ev["results"])==3 and all(x["receipt"]==sha(d/x["split"]/"done.json") for x in ev["results"])
            logs=[json.loads(line) for line in (d/"training.jsonl").read_text().splitlines()]
            assert len(logs)==10 and not any(x["best_updated"] for x in logs)
            counts=tr["events"]
            assert counts.get("active",0)+counts.get("stable",0)==ack["sites"]
            if part=="receipts":
                yield dict(seed=sd,arm=a,weight=ev["checkpoint"],steps=ack["steps"],
                    train_seconds=round(tr["elapsed"],2),peak=tr["peak"],active=counts.get("active",0),
                    stable=counts.get("stable",0),changed=counts.get("changed",0),
                    hold_nodes=counts["hold"],masked_reach=counts["reach"],masked_distance=counts["distance"],
                    masked_parent=counts["parent"],parent_only=counts["parent_only"],
                    val_correct=tr["val"]["correct"],val_n=tr["val"]["eligible"],
                    max_preclip=max(x["max_preclip_norm"] for x in logs),
                    clipped=sum(x["clipped_steps"] for x in logs))
                continue
            for sp,n in SPLITS.items():
                folder=d/sp
                assert sha(folder/"rounds.csv")==read(folder/"done.json")["files"]["rounds.csv"]
                rows=list(csv.DictReader((folder/"rounds.csv").open()))
                table={(x["mode"],int(x["offset"])):x for x in rows}
                assert len(rows)==len(table)==202
                o=dict(split=sp,hold="short",arm=a,seed=sd,nodes=n)
                for mode in ("FR","TF"):
                    for k in range(101):
                        x=table[mode,k]
                        assert int(x["nodes"])==n and 0<=int(x["correct"])<=n
                        if k in K:o[f"{mode}_{k}"]=int(x["correct"])
                yield o
def emit(rows):
    w=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader();w.writerows(rows)
if __name__=="__main__":
    assert __debug__ and sys.argv[2] in ("receipts","counts")
    emit(list(extract(Path(sys.argv[1]), SEEDS if len(sys.argv)<4 else [int(sys.argv[3])],sys.argv[2])))
