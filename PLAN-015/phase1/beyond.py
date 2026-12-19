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

def beyond():
    base = Path("PLAN-012/results-beyond-cd")
    lens = (6,12,15,16,20,24,32,48,64)
    tables = defaultdict(list)
    for task, path, size, paper in [("KG","kg-r8-d8",100,0),("Poly","poly-11",11,-1),
                                    ("FSC","fsc-s16-f8-a100",16,-1)]:
        for seed in (17,18,19):
            folder = base / path / str(seed)
            info = read(folder / "done.json")
            assert (info["task"], info["seed"]) == (path,seed)
            for file in ["C/cases.jsonl.gz","C/clean-rounds.csv","C/training.json"]:
                assert sha(folder / file) == info["files"][file]
            cfg = read(folder/"C/training.json")["settings"]
            assert cfg["training"]=="normal" and cfg["mode"]=="mr" and cfg["steps"]==100000
            key = dict(task=task,seed=seed)
            tables["identities"].append(dict(**key,weight=info["checkpoint_sha256"]["C"],
                                              cases=info["files"]["C/cases.jsonl.gz"]))
            data = defaultdict(list)
            with gzip.open(folder/"C/cases.jsonl.gz","rt") as src:
                for line in src:
                    z = json.loads(line)
                    data[z["split"],z["n"]].append(z)
            assert len(data) == len(lens)*2
            with (folder/"C/clean-rounds.csv").open() as src:
                old = {(z["split"],int(z["n"]),int(z["r"])):z for z in csv.DictReader(src)}
            # Infer a deterministic operation table only from reference steps in dev.
            trans = {}
            for n in lens:
                for z in data["dev",n]:
                    for v,x,w in zip(z["oracle"][:-1],z["tokens"][1:],z["oracle"][1:],strict=True):
                        assert trans.setdefault((v,x),w)==w
            assert len(trans)==size*(10 if task=="Poly" else 8)
            for x in {x for v,x in trans}:
                assert sorted(trans[v,x] for v in range(size)) == list(range(size))
            if task=="Poly":
                assert all((v*x+1)%11==w for (v,x),w in trans.items())
            for split in ("dev","test"):
                scores = Counter()
                cells = []
                for n in lens:
                    group = data[split,n]
                    assert sorted((q["batch"],q["i"]) for q in group)==[(i,j) for i in range(8) for j in range(32)]
                    p,y,x = (np.array([z[col] for z in group]) for col in ["native","oracle","tokens"])
                    assert p.shape==(256,n+4) and y.shape==x.shape==(256,n)
                    assert (x[:,0]==y[:,0]).all()
                    assert all(trans[v,o]==w for v,o,w in zip(y[:,:-1].flat,x[:,1:].flat,y[:,1:].flat))
                    for r in range(1,n+5):
                        row=old[split,n,r]
                        for label,k in (("aligned_r",min(r,n-1)),("aligned_r_minus_1",min(r-1,n-1)),("final",n-1)):
                            assert int(row[label])==int((p[:,r-1]==y[:,k]).sum())
                    if n>=12:
                        # Compare offsets on identical middle rounds, excluding both endpoints.
                        r=np.arange(4,n-4)
                        hits=[int((p[:,r-1]==y[:,r+d]).sum()) for d in range(-3,4)]
                        if n in (12,15,16,20,24):
                            scores.update(dict(zip(range(-3,4),hits)))
                        tables["offsets"].append(dict(**key,split=split,n=n,trials=len(r)*len(p),
                            **{f"d{d:+}":v for d,v in zip(range(-3,4),hits)}))
                    cells.append((n,p,y,x))
                if split=="dev":
                    offset=max(scores,key=scores.get)
                for n,p,y,x in cells:
                    if n<12: continue
                    final=p[:,n-1]==y[:,-1]
                    # r starts at 1. r+d is an algorithm index, s0 is the input.
                    r=np.arange(max(1,-offset), min(n-1,n-1-offset)+1)
                    k=r+offset
                    assert k.min()>=0 and k.max()<n
                    hit=p[:,r-1]==y[:,k]
                    common=dict(**key,split=split,n=n,d=offset)
                    mid=np.arange(4,n-4)
                    sel=(p[:,mid-1]==y[:,mid+offset])
                    orig=(p[:,mid-1]==y[:,mid+paper])
                    ref=y[:,mid+offset] != y[:,mid+paper]
                    chance=(p[:,mid-1]==np.roll(y[:,mid+offset],1,axis=0))
                    tables["alignment"].append(dict(**common,mid=sel.size,hit=int(sel.sum()),
                        paper=int(orig.sum()),other_question=int(chance.sum()),
                        diff=int(ref.sum()),hit_diff=int((sel&ref).sum()),paper_diff=int((orig&ref).sum()),
                        N=len(p),last_scored=int(hit[:,-1].sum()),final=int(final.sum()),
                        r6=int((p[:,5]==y[:,6+offset]).sum()),r6_paper=int((p[:,5]==y[:,6+paper]).sum())))
                    if split!="test": continue
                    def next_step(err, first):
                        i=np.where(err)[0]
                        j=first[i]
                        v=p[i,r[j]-1]
                        op=x[i,k[j]+1]
                        new=p[i,r[j]]
                        valid=(v>=0)&(v<size)
                        cont=np.array([trans.get((a,b),-1000) for a,b in zip(v,op)])
                        a=(new==cont)
                        b=(new==y[i,k[j]+1])
                        assert not (a&b).any()
                        if task=="Poly":
                            predicted=(v-y[i,k[j]])*op%11
                            assert (a==(valid & (new<size) & ((new-y[i,k[j]+1])%11==predicted))).all()
                        late=j>=3
                        return dict(valid_wrong=int(valid.sum()),continued=int(a.sum()),immediate=int(b.sum()),
                            continued_after3=int((a&late).sum()),immediate_after3=int((b&late).sum()))
                    tables["returns"].append(dict(**key,n=n,d=offset,r_first=int(r[0]),r_last=int(r[-1]),
                                         **calc(~hit,final,next_step)))
                    # Sensitivity: a mismatch at k can still match the adjacent state.
                    # Only compare immediately preceding/following gold labels, never
                    # change the reference clock on a per-example basis.
                    ix=np.arange(1,n-1)
                    eq=p[:,ix-1]
                    same=eq==y[:,ix]
                    ahead=eq==y[:,ix+1]
                    seq=~hit
                    first=np.where(seq,np.arange(len(r)),len(r)).min(1)
                    test=first < len(r)-1
                    z=np.where(test)[0]
                    j=first[z]
                    v=p[z,r[j]-1]
                    kk=k[j]
                    prev=(kk>0)&(v==y[z,np.maximum(0,kk-1)])
                    nxt=(kk<n-1)&(v==y[z,np.minimum(n-1,kk+1)])
                    back=hit[z,j+1]
                    later=hit & (np.arange(len(r))>first[:,None])
                    first_back=np.where(later,np.arange(len(r)),len(r)).min(1)
                    stay=(first_back<len(r))&~(seq&(np.arange(len(r))>first_back[:,None])).any(1)
                    assert not np.any(stay & ~test)
                    for name,keep in [("all",j>=0),("after3",j>=3)]:
                        a=keep&~(prev|nxt)
                        horizon=keep&(j+3<len(r))
                        triple=(np.arange(len(r))[None,:]-j[:,None])
                        triple=(((triple>=1)&(triple<=3))&hit[z]).sum(1)==3
                        tables["neighbors"].append(dict(**key,n=n,group=name,first=int(keep.sum()),
                            prev=int((keep&prev).sum()),next=int((keep&nxt).sum()),
                            either=int((keep&(prev|nxt)).sum()),immediate_prev=int((keep&prev&back).sum()),
                            stay_prev=int((keep&prev&stay[z]).sum()),other=int(a.sum()),
                            immediate_other=int((a&back).sum()),stay_other=int((a&stay[z]).sum()),
                            final_other=int((a&final[z]).sum()),room3=int(horizon.sum()),
                            three_next=int((horizon&triple).sum())))
                    if task in ("KG","Poly","FSC"):
                        use=(j>=3)&(j+3<len(r))&~(prev|nxt)
                        zz=z[use]
                        jj=j[use]
                        a0=p[zz,r[jj]-1]
                        inp=x[zz,k[jj]+1]
                        claimed=np.array([trans.get((aa,bb),-1000) for aa,bb in zip(a0,inp)],dtype=int)
                        actual=p[zz,r[jj]]
                        t3=hit[zz,jj+1]&hit[zz,jj+2]&hit[zz,jj+3]
                        tables["strict"].append(dict(**key,n=n,d=offset,eligible=len(zz),
                            valid=int(((a0>=0)&(a0<size)).sum()),follow_wrong=int((claimed==actual).sum()),
                            immediate=int(hit[zz,jj+1].sum()),next3=int(t3.sum()),
                            back_any=int(later[zz].any(1).sum()),stay=int(stay[zz].sum()),
                            stay3=int((stay[zz]&(first_back[zz]<=len(r)-3)).sum()),
                            final=int(final[zz].sum()),next3_final=int((t3&final[zz]).sum())))
                        if task=="Poly" and seed==19 and n==32:
                            for kind,m in [("return",t3&stay[zz]&final[zz]),("continued",claimed==actual),
                                           ("relapse",t3&~stay[zz]&~final[zz])]:
                                if m.any():
                                    l=int(np.where(m)[0][0])
                                    ix0=int(zz[l])
                                    tables["poly_examples"].append(dict(kind=kind,batch=ix0//32,i=ix0%32,
                                        first_r=r[jj[l]],next_continuation=claimed[l],
                                        tokens=" ".join(map(str,x[ix0])),reference=" ".join(map(str,y[ix0])),
                                        native=" ".join(map(str,p[ix0,:n]))))
                    if task=="KG":
                        # Two fixed clocks, plus a deliberately permissive union for diagnosis.
                        diff=same|ahead
                        switched=diff.all(1)&~same.all(1)&~ahead.all(1)
                        tables["kg_clocks"].append(dict(seed=seed,n=n,N=len(p),
                            all_r=int(same.all(1).sum()),all_plus=int(ahead.all(1).sum()),
                            both=int((same.all(1)&ahead.all(1)).sum()),union=int(diff.all(1).sum()),
                            mixed_only=int(switched.sum()),neither=int((~diff).sum()),total=eq.size,
                            wrong_plus=int((~ahead).sum()),final=int(final.sum())))
                    if n in (15,32,48):
                        for rr,kk,col in zip(r,k,hit.T):
                            tables["rounds"].append(dict(**key,n=n,r=rr,k=kk,hit=int(col.sum()),N=len(p)))
                    if n in (15,32) and task in ("KG","Poly"):
                        # One deterministic test example per pattern, no filtering of totals.
                        for pattern,mask in [("early",~hit[:,0]&final),("late",hit[:,:3].all(1)&~hit[:,3:-1].all(1))]:
                            if mask.any():
                                i=int(np.where(mask)[0][0])
                                series=lambda a:" ".join(map(str,a))
                                tables["examples"].append(dict(**key,n=n,pattern=pattern,batch=i//32,i=i%32,
                                  d=offset,oracle=series(y[i]),out=series(p[i,:n])))
    for name,rows in tables.items():
        emit(name,rows)


if __name__ == "__main__":
    beyond()
