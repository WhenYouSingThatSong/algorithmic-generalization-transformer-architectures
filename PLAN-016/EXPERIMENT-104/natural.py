"""Read-only PLAN-016 natural trajectory analysis. Run with python -B from PLAN-014/results-frozen-h100/.
Uses the original tmp/ cache and cases. One argument: a new output directory. No model loads.
"""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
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


arms = ("A","C0","C","D")
splits = ("sparse","depth20","test_id")
manifest = json.loads(Path("manifest.json").read_text())["files"]
for f in ("cases-done.json","spec.json","points.csv","paired.csv",*(s+"-index.csv" for s in splits)):
    verify(Path(f),manifest[f])
receipt = json.loads(Path("cases-done.json").read_text())
verify(Path("spec.json"),receipt["spec"])
spec = json.loads(Path("spec.json").read_text())



# The cause of a wrong output cannot be read off the neighbor codes.
# Classify previous observed states only, never hidden activations.
ZONE = ['clear','two_only','direct_safe','misleading']
POINTS = {(r['split'],int(r['seed']),r['case'],int(r['offset'])):r
          for r in rows('points.csv') if r['mode']=='FR'}


def pack(split,seed):
    tables=defaultdict(list)
    def add(name,**kw):
        tables[name].append(dict(split=split,seed=seed,**kw))
    with ExitStack() as stack:
        db=[]
        for arm in arms:
            k=f'{arm}-{seed}-{split}/FR.npz'
            verify(CASES/k,receipt['files'][k])
            z=stack.enter_context(np.load(CASES/k))
            check(len(z.files)==500,k)
            db.append(z)
        # Group by true H to allow vectorized masking. Source is always anchored.
        by_h=defaultdict(list)
        for graph,h,s,u,w,d in graphs(split,spec):
            n=len(u)
            raw=np.stack([z[graph] for z in db])
            check(raw.shape==(4,h+100,n,3),graph)
            y=np.where(raw[:,:,:,1],raw[:,:,:,0].astype(np.int16),-1)
            y[:,:,s]=d[0,s]
            by_h[h].append((s,u,w,d.astype(np.int16),y))

    parts=defaultdict(list)
    for h,exs in by_h.items():
        start=0
        edges=[];weights=[];truth=[];pred=[];ids=[]
        for s,u,w,d,y in exs:
            edges.append(np.where(u>=0,u+start,-1)); weights.append(w)
            ids.extend(start+i for i in range(len(u)) if i!=s)
            start+=len(u)
            truth.append(d)
            pred.append(y)
        u=np.concatenate(edges)[ids]
        w=np.concatenate(weights)[ids].astype(np.int16)
        d=np.concatenate(truth,axis=1)
        y=np.concatenate(pred,axis=2)
        for phase,begin,end in [('pre',0,h),('post',h,h+100)]:
            gt=d[np.minimum(np.arange(begin,end+1),h)]
            vals=y[:,begin:end]
            prev=(y[:,h-1:h+99] if begin else np.concatenate(
                [np.broadcast_to(d[:1],(4,1,start)),vals[:,:-1]],axis=1))
            ok=vals[:,:,ids]==gt[None,1:,ids]
            prevbad=prev!=gt[None,:-1]
            one=np.zeros_like(prevbad)
            # also need incoming errors for the source? source is immutable
            # in the explicit fields, but its representation can be read downstream.
            all_u=np.concatenate([np.where(e[1]>=0,e[1]+off,-1) for e,off in
                                  zip(exs,np.cumsum([0]+[len(e[1]) for e in exs[:-1]]))])
            for j in range(u.shape[1]):
                one |= prevbad[:,:,all_u[:,j]] & (all_u[:,j]>=0)
            two=np.zeros_like(ok)
            dst=np.full(ok.shape,30000,dtype=np.int16)
            same=np.ones(ok.shape[1:],bool)
            for j in range(u.shape[1]):
                p=u[:,j]
                legal=(p>=0)
                two |= one[:,:,p] & legal
                v=prev[:,:,p]
                same &= (v[2]==v[3]) | ~legal
                np.minimum(dst,np.where((v>=0)&legal,v+w[:,j],30000),out=dst)
            dst[dst==30000]=-1
            harmful=dst!=gt[None,1:,ids]
            one=one[:,:,ids]
            check(not (harmful & ~one).any(),(split,phase,'one'))
            zones=np.where(harmful,3,np.where(one,2,two.astype(int))).astype(np.int8)
            signed=vals[:,:,ids]-gt[None,1:,ids]
            pressure_sign=np.sign(dst-gt[None,1:,ids]).astype(np.int8)
            endok=y[:,-1,ids]==d[-1,ids]
            startok=~prevbad[:,0,ids]
            parts[phase].append((h,ok,zones,same,startok,signed,endok,dst==vals[:,:,ids],
                                 (gt[1:,ids]!=gt[:-1,ids]),gt[1:,ids]>=0,pressure_sign))

    for phase,lst in parts.items():
        # Pad AFTER the last pre-H row; each graph gets exactly H opportunities.
        L=max(x[1].shape[1] for x in lst)
        def cat(i,pad=0):
            chunks=[]
            for x in lst:
                a=x[i]
                if i not in (4,6) and a.shape[-2]<L:
                    a=np.pad(a,[(0,0)]*(a.ndim-2)+[(0,L-a.shape[-2]),(0,0)],constant_values=pad)
                chunks.append(a)
            return np.concatenate(chunks,axis=-1)
        ok,z,same,startok,sign,endok,follow,change,reach,pdir=[cat(i,1 if i==1 else 0) for i in range(1,11)]
        times=np.arange(L)[:,None]
        lengths=np.concatenate([np.full(x[1].shape[-1],x[1].shape[1]) for x in lst])
        avail=times<lengths
        n=len(lengths)
        idx=np.arange(n)
        last=ok[:,lengths-1,idx]
        check(last.shape==(4,n),last.shape)
        # first failure only, restoring each node to the risk set at H for post.
        at=ok.argmin(1)
        at[ok.all(1)]=L
        risk=(times<=at[:,None,:]) & avail & startok[:,None,:]
        co=startok[2]&startok[3]
        common=startok.all(0)
        bothrisk=risk[2]&risk[3]


        # Classify each pair by the errors present one step before the first break.
        cz,dz=z[2],z[3]
        def paired_grid(label,grid,labels):
            for i,name in enumerate(labels):
                mask=bothrisk & (grid==i)
                cc=mask & ~ok[2]; dd=mask & ~ok[3]
                entry=(cc|dd).any(0)
                add(label,phase=phase,zone=name,opps=mask.sum(),nodes=mask.any(0).sum(),
                    cfirst=(cc & ~dd).sum(),dfirst=(dd & ~cc).sum(),tie=(cc&dd).sum(),
                    cwrong_end=(entry & ~last[2]).sum(),dwrong_end=(entry & ~last[3]).sum(),
                    cwrong_100=(entry & ~endok[2]).sum(),dwrong_100=(entry & ~endok[3]).sum())
        grid=2*(cz>0)+(dz>0)
        paired_grid('pair',grid,['clear','D_only','C_only','both'])
        paired_grid('pressure',np.where((cz==3)&(dz==3)&same,4,
                    2*(cz==3)+(dz==3)),['neither','D_only','C_only','both_diff','both_same'])
        # Take one observation per node, at the first misleading one-hop input.
        # Separate each model's first exposure and the pair's first exposure.
        def first_time(mask):
            return mask & (times==mask.argmax(0))
        pc,pd=cz==3,dz==3
        union=first_time(bothrisk&(pc|pd))
        for label,mask in [('C_only',union&pc&~pd),('D_only',union&pd&~pc),
                           ('both_same',union&pc&pd&same),('both_diff',union&pc&pd&~same)]:
            cc=mask&~ok[2]; dd=mask&~ok[3]
            add('encounter',phase=phase,zone=label,n=mask.sum(),c_only=(cc&~dd).sum(),
                d_only=(dd&~cc).sum(),tie=(cc&dd).sum(),neither=(mask&~cc&~dd).sum(),
                c_endbad=(mask.any(0)&~last[2]).sum(),d_endbad=(mask.any(0)&~last[3]).sum())
        for ai in (2,3):
            exposed=bothrisk & (z[ai]==3)
            first=first_time(exposed)
            for label,q in [('all',first),('lower',first&(pdir[ai]<0)),('higher',first&(pdir[ai]>0))]:
                bad=q&~ok[ai]
                add('onset',phase=phase,arm=arms[ai],zone=label,n=q.sum(),opps=(exposed&q.any(0)).sum(),
                    error=bad.sum(),matches=(bad&follow[ai]).sum(),endbad=(q.any(0)&~last[ai]).sum())
        # Identical timing of the first observed error gives equal follow-up.
        joint=bothrisk & ~ok[2] & ~ok[3]
        for ai in (2,3):
            for label,q in [('all',joint),('both_same',joint&pc&pd&same)]:
                nodes=q.any(0)
                back=ok[ai]&avail&(times>at[ai])
                add('joint',phase=phase,arm=arms[ai],zone=label,n=nodes.sum(),
                    back=(nodes&back.any(0)).sum(),relapse=(nodes&((~ok[ai])&
                    np.maximum.accumulate(back,axis=0)).any(0)).sum(),endbad=(nodes&~last[ai]).sum())
        for ai,a in enumerate(arms):
            own=risk[ai]
            wrong=~ok[ai] & avail
            prev_ok=np.vstack((startok[ai],ok[ai,:-1]))
            # All transitions and first failure of each initially correct node.
            for zone,name in enumerate(ZONE):
                q=z[ai]==zone
                exp=own & q
                fail=exp & wrong
                hit=fail.any(0)
                active=prev_ok & avail & q
                add('exposure',phase=phase,arm=a,zone=name,opps=exp.sum(),nodes=exp.any(0).sum(),
                    first=fail.sum(),first_end_bad=(hit&~last[ai]).sum(),
                    matching=(fail&follow[ai]).sum(),minus1=(fail&(sign[ai]==-1)&reach).sum(),
                    plus1=(fail&(sign[ai]==1)).sum(),
                    all_opps=active.sum(),all_errors=(active&wrong).sum(),
                    stable_opps=(exp&~change).sum(),stable_errors=(fail&~change).sum())
            if phase=='post':
                for offset in (0,1,2,5,10,20,50,100):
                    now=startok[ai] if offset==0 else ok[ai,offset-1]
                    ref=POINTS[split,seed,a,offset]
                    check(now.sum()==int(ref['correct']) and n==int(ref['nodes']),ref)
                    add('curve',arm=a,offset=offset,n=n,correct=now.sum(),
                        lost=(startok[ai]&~now).sum(),gained=(~startok[ai]&now).sum(),
                        common=common.sum(),shared_ok=(common&now).sum(),
                        shared_ever_bad=(common&(at[ai]<offset)).sum())
            for level,base in [('own',startok[ai]),('common',common)]:
                broken=base & (at[ai]<L)
                after=times>at[ai]
                back=ok[ai]&after&avail
                anyback=back.any(0)
                again=wrong&np.maximum.accumulate(back,axis=0)
                add('history',phase=phase,arm=a,start=level,n=base.sum(),first=broken.sum(),
                    through=(base&~broken).sum(),never_back=(broken&~anyback).sum(),
                    back=(broken&anyback).sum(),relapse=(broken&again.any(0)).sum(),
                    endbad=(base&~last[ai]).sum(),first5=(base&(at[ai]<5)).sum(),
                    back_endbad=(base&~last[ai]&anyback).sum(),
                    risk10=(base&(at[ai]+10<lengths)).sum(),
                    back10=(base&(at[ai]+10<lengths)&(back & (times<=at[ai]+10)).any(0)).sum())
            if phase=='post':
                init_bad=~startok[ai]
                recovered=ok[ai].any(0)
                relapse=(wrong & np.maximum.accumulate(ok[ai],axis=0)).any(0)
                add('balance',arm=a,n=n,start_bad=init_bad.sum(),lost=(~init_bad&~last[ai]).sum(),
                    gained=(init_bad&last[ai]).sum(),end_bad=(~last[ai]).sum(),
                    recovered=(init_bad&recovered).sum(),relapse=(init_bad&relapse).sum(),
                    bad_all=(init_bad&~recovered).sum(),ever_lost=(~init_bad&wrong.any(0)).sum(),
                    wrong_rounds=wrong.sum(),cw=(prev_ok&wrong).sum(),wc=(~prev_ok&ok[ai]).sum())
        for label,which in [('both_ok',co),('C_bad',~startok[2]&startok[3]),('D_bad',startok[2]&~startok[3]),('both_bad',~startok[2]&~startok[3])]:
            if phase=='pre' and label!='both_ok': continue
            for ai,a in enumerate(arms):
                add('cohorts',phase=phase,cohort=label,arm=a,n=which.sum(),start=(which&startok[ai]).sum(),
                    end=(which&last[ai]).sum(),final=(which&endok[ai]).sum(),
                    wrong_rounds=(~ok[ai][:,which]).sum(),ever_ok=(ok[ai][:,which]&avail[:,which]).any(0).sum())
    return tables


if __name__=='__main__':
    out=Path(sys.argv[1])
    out.mkdir(exist_ok=False)
    inputs=[(s,seed) for s in splits for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(pack,*(zip(*inputs))))
    for name in results[0]:
        table=[r for d in results for r in d[name]]
        with (out/(name+'.csv')).open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=table[0],lineterminator='\n')
            writer.writeheader()
            writer.writerows(table)
        print(name,len(table),flush=True)
