"""Cross-check matched donor coverage before replay, using stored test outputs."""
import csv, gzip, json, sys, random, hashlib
from pathlib import Path

ARMS=("normal","hold")

def pairs(records, seed, n):
    # Common donor identity across both models, different examples, matched length.
    def good(r):
        return all(r["pred"][m][0]==r["y"] for m in ARMS)
    pool=[i for i,r in enumerate(records) if good(r)]
    rng=random.Random(f"eq-replay/{seed}/{n}")
    sites=[]
    for i in pool:
        same=[j for j in pool if records[j]["y"]==records[i]["y"]
              and records[j]["tokens"]!=records[i]["tokens"]]
        diff=[j for j in pool if records[j]["y"]!=records[i]["y"]]
        if same and diff:
            sites.append((i,rng.choice(same),rng.choice(diff)))
    return sites



def review(root):
    out=csv.writer(sys.stdout,lineterminator="\n")
    out.writerow(["seed","n","both","stable","samewrong","fixedwrong","eligible","stable_eligible","site_hash"])
    for seed in (17,18,19):
        bank={12:[],32:[],36:[]}
        with gzip.open(root/f"{seed}-paired.jsonl.gz","rt") as raw:
            for line in raw:
                r=json.loads(line)
                if r["n"] in bank:
                    a=bank[r["n"]]
                    assert len(a)==r["i"] and seed==r["seed"]
                    a.append(r)
        for n,a in bank.items():
            assert len(a)==512
            both=set()
            stable=set()
            wrong=fixed=0
            for i,r in enumerate(a):
                p,q=(r["pred"][m] for m in ARMS)
                if p[0]==q[0]==r["y"]:
                    both.add(i)
                    if len(set(p+q))==1:
                        stable.add(i)
                elif 0<=p[0]==q[0]<16:
                    wrong+=1
                    fixed+=len(set(p+q))==1
            sites=pairs(a,seed,n)
            checked=set()
            for i,s,d in sites:
                assert i not in checked and {i,s,d}<=both and len({i,s,d})==3
                assert a[i]["y"]==a[s]["y"]!=a[d]["y"] and a[i]["tokens"]!=a[s]["tokens"]
                checked.add(i)
            out.writerow([seed,n,len(both),len(stable),wrong,fixed,len(checked),len(stable & checked),
                          hashlib.sha256(json.dumps(sites).encode()).hexdigest()])


if __name__=="__main__":
    review(Path(sys.argv[1]))
