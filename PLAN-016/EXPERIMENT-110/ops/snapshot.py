"""Read existing runs, separate training validation from pending evaluations."""
import json
import sys
from pathlib import Path
from archive import sha, read, emit, SEEDS, SPLITS, K

def paired_train(root,seed):
    folders = [root/"runs"/f"{a}-short-{seed}" for a in "CD"]
    hist = Path("tmp/plan014-s2-d01/runs")/f"seed-{seed}"/"steps.jsonl"
    def events(r):
        return [[z[k] for k in ("graph","t","target","donor","delta")] for z in r.get("transfers",[])]
    with (folders[0]/"steps.jsonl").open() as c,(folders[1]/"steps.jsonl").open() as d,hist.open() as old:
        n = 0
        for j,lines in enumerate(zip(c,d,old,strict=True),1):
            x,y,z = map(json.loads,lines)
            assert all(x[k] == y[k] for k in ("ids","H","teacher_graph_rounds","slack","lr","step"))
            assert x["step"] == j and y["slack"] == z["slack"] and events(y) == events(z) and not events(x)
            n += len(events(y))
        assert j == 6250 and n > 0
    for arm, folder in zip("CD", folders):
        receipt = read(folder/"trained.json")
        assert receipt["seed"] == seed and receipt["arm"] == arm and receipt["hold"] == "short"
        assert all(sha(folder/f)==v for f,v in receipt["hashes"].items())
        logs = [json.loads(line) for line in (folder/"training.jsonl").read_text().splitlines()]
        assert len(logs) == 10 and not any(x["best_updated"] for x in logs)
        counts = receipt["events"]
        assert counts.get("active",0) + counts.get("stable",0) == (n if arm == "D" else 0)
        yield dict(seed=seed,arm=arm,weight=receipt["hashes"]["last.pt"],steps=j,
                   train_seconds=round(receipt["elapsed"],2),peak=receipt["peak"],
                   active=counts.get("active",0),stable=counts.get("stable",0),changed=counts.get("changed",0),
                   val_correct=receipt["val"]["correct"],val_n=receipt["val"]["eligible"],
                   max_preclip=max(x["max_preclip_norm"] for x in logs),
                   clipped=sum(x["clipped_steps"] for x in logs))

def evaluated(root,train):
    for r in train:
        d = root/"runs"/f"{r['arm']}-short-{r['seed']}"
        if not (d/"evaluated.json").exists():
            print("not evaluated", d, file=sys.stderr)
            continue
        ev = read(d/"evaluated.json")
        assert r["weight"] == ev["checkpoint"]
        assert len(ev["results"]) == 3 and {x["split"] for x in ev["results"]} == set(SPLITS)
        for x in ev["results"]:
            sp = x["split"]
            folder = d/sp
            assert sha(folder/"done.json") == x["receipt"]
            assert sha(folder/"rounds.csv") == read(folder/"done.json")["files"]["rounds.csv"]
            import csv
            with (folder/"rounds.csv").open() as f:
                rows = list(csv.DictReader(f))
            table = {(a["mode"],int(a["offset"])): a for a in rows}
            assert len(table) == len(rows) == 202
            n = SPLITS[sp]
            o = dict(split=sp,hold="short",arm=r["arm"],seed=r["seed"],nodes=n)
            for mode in ("FR","TF"):
                for k in range(101):
                    a = table[mode,k]
                    assert int(a["nodes"]) == n and 0 <= int(a["correct"]) <= n
                    if k in K:
                        o[f"{mode}_{k}"] = int(a["correct"])
            yield o

if __name__ == "__main__":
    assert __debug__
    root = Path(sys.argv[1])
    train = [row for s in SEEDS for row in paired_train(root,s)]
    with (root/"train-verified.csv").open("x") as f:
        original = sys.stdout
        sys.stdout = f
        emit(train)
        sys.stdout = original
    emit(list(evaluated(root,train)))
