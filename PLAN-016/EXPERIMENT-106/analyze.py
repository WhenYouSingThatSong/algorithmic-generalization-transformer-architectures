"""PLAN-016 / 106. Run from the server repository root with Python and NumPy.
Only reads cached graphs and frozen outputs. Output must be a fresh directory.
"""
import csv, hashlib, json, sys
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import numpy as np

base=Path("tmp/plan014-frozen-h100-v1")
new=Path("tmp/plan016-exp105-v1")
hist=base/"cases"
old=json.loads((hist/"done.json").read_text())["files"]
spec=json.loads((base/"spec.json").read_text())
arms=["Cn","Dn","Cs","Ds","Cl","Dl"]
pairs=[(0,1),(2,3),(4,5),(3,5),(2,4),(1,3),(0,2)]
seeds=[42,1234,7,2024,2025,2026,7777]
splits=["sparse","depth20","test_id"]

def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def verify(p,h):
    if hashlib.sha256(p.read_bytes()).hexdigest()!=h:
        raise ValueError(str(p))

def datasets(split):
    with np.load(Path("tmp/plan014-stage1-wide-cache")/(split+".npz")) as f:
        digest=hashlib.sha256()
        index,u,w,d,p=[f[k] for k in ("index","neighbors","weights","distance","parent_bits")]
        for k,x in zip(("index","neighbors","weights","distance","parent_bits"),(index,u,w,d,p)):
            digest.update(str((k,x.dtype.str,x.shape)).encode())
            digest.update(memoryview(x).cast("B"))
        meta=json.loads(str(f["meta"]))
        assert meta["payload_sha256"]==digest.hexdigest()==spec["payloads"][split]
    keys=rows(base/(split+"-index.csv"))
    assert len(keys)==len(index)==500
    for i,r in enumerate(keys):
        j,k,n,s,b,h=map(int,index[i,:6])
        key=str(meta["seed_start"]+i)
        assert [int(r[x]) for x in ("graph","n","H","source","b")]==[int(key),n,h,s,b]
        truth=d[k:k+n*(h+1)].reshape(h+1,n).astype("i2")
        assert (truth[-1]>=0).all() and (truth[-2]==truth[-1]).all()
        yield key,s,h,u[j:j+n].astype(int),w[j:j+n].astype("i2"),truth

def case(a,split,seed):
    if a[1]=="s":
        p=hist/f"{a[0]}-{seed}-{split}"
        verify(p/"done.json",old[p.name+"/done.json"])
    else:
        hold="none" if a[1]=="n" else "long"
        run=new/"runs"/f"{a[0]}-{hold}-{seed}"
        p=run/split
        ev=json.loads((run/"evaluated.json").read_text())
        tr=json.loads((run/"trained.json").read_text())
        verify(p/"done.json",next(x["receipt"] for x in ev["results"] if x["split"]==split))
        assert (tr["seed"],tr["hold"],tr["arm"])==(seed,hold,a[0])
    record=json.loads((p/"done.json").read_text())
    assert (record["seed"],record["arm"],record["split"],record["graphs"],record["through"])==(seed,a[0],split,500,100)
    if a[1]!="s":
        assert record["checkpoint"]==tr["hashes"]["last.pt"]==ev["checkpoint"]
    for f in ["FR.npz","rounds.csv","history.csv","branches.csv","signals.csv","sites.csv","interventions.npz","advancement.csv","repeat.csv"]+(["hidden.csv","zero_base.csv"] if split=="sparse" else []):
        verify(p/f,record["files"][f])
    return p

def count(x):
    return int(np.count_nonzero(x))

def analyse(item):
    split,seed=item
    tables=defaultdict(list)
    def put(table,**r):
        tables[table].append(dict(split=split,seed=seed,**r))
    paths=[case(a,split,seed) for a in arms]
    examples=list(datasets(split))
    buckets=defaultdict(Counter)
    for i,p in enumerate(paths):
        rr=rows(p/"rounds.csv")
        assert len(rr)==202
        for mode in ["FR","TF"]:
            block=[r for r in rr if r["mode"]==mode]
            assert [int(r["offset"]) for r in block]==list(range(101))
            for t,r in enumerate(block):
                if t in (0,1,2,5,10,20,50,75,100):
                    put("curve",arm=arms[i],mode=mode,t=t,**{k:int(r[k]) for k in ["nodes","correct","distance","pred","graph_exact","missed"]})
        for r in rows(p/"advancement.csv"):
            if r["mode"]=="FR" and r["feature"]=="all":
                put("advance",arm=arms[i],state=r["state"],**{k:int(r[k]) for k in ("n","hits","held","missed")})
        for r in rows(p/"signals.csv"):
            if r["mode"]=="FR" and r["axis"]=="extra" and r["group"]=="all" and int(r["t"]) in (0,5,20,50,100):
                put("signals",arm=arms[i],t=int(r["t"]),n=int(float(r["n"])),
                    **{k:float(r[k])/float(r["n"]) for k in ("margin","entropy","gate","h_norm","h_step","ln_step")},
                    **{k:sum(float(r[f"{k}_{j}"]) for j in range(4))/(4*float(r["n"])) for k in ("best_L1","best_L2","self_L1","self_L2")})
        if split=="sparse":
            for r in rows(p/"hidden.csv"):
                put("hidden",arm=arms[i],mode=r["mode"],**{k:int(r[k]) for k in ("n","hits","joint","pred")})
            bz=[r for r in rows(p/"zero_base.csv") if r["offset"]=="50"]
            assert len(bz)==500
            put("base",arm=arms[i],**{k:sum(int(r[k]) for r in bz) for k in ("n","original","shifted")})
        for r in rows(p/"branches.csv"):
            if r["anchor"] in ("0","50") and r["mode"] in ("identity","fr_tf","truth_fr","truth_tf","hard_distance","zero","shuffle") and r["zone"]=="all" and r["window"] in ("1","20"):
                put("switch",arm=arms[i],anchor=r["anchor"],mode=r["mode"],t=r["window"],
                    **{k:int(r[k]) for k in ("n","clean","hits","rescued","harmed")})
    groups=defaultdict(list)
    with ExitStack() as stack:
        db=[stack.enter_context(np.load(p/"FR.npz")) for p in paths]
        for key,s,h,u,w,d in examples:
            y=np.stack([z[key] for z in db])
            n=len(u)
            assert y.shape==(6,h+100,n,3)
            y=np.where(y[:,:,:,1],y[:,:,:,0].astype("i2"),-1)
            y[:,:,s]=d[0,s]
            groups[h].append((s,u,w,d,y))
    for h,items in groups.items():
        offset=0
        edges=[]; weights=[]; truths=[]; predictions=[]; keep=[]; sizes=[]
        for s,u,w,d,y in items:
            edges.append(np.where(u<0,-1,u+offset))
            weights.append(w)
            truths.append(d)
            predictions.append(y)
            keep.extend(i+offset for i in range(len(u)) if i!=s)
            sizes.append(len(u)-1)
            offset+=len(u)
        v=np.asarray(keep)
        starts=np.cumsum([0]+sizes[:-1])
        u=np.concatenate(edges)
        w=np.concatenate(weights)
        d=np.concatenate(truths,axis=1)
        y=np.concatenate(predictions,axis=2)
        t=d[np.minimum(np.arange(h+101),h)]
        bad=(y!=t[None,1:,:])
        prev=np.concatenate([np.broadcast_to(d[:1],(6,1,offset)),y[:,:-1]],1)
        wrong=prev!=t[None,:-1,:]
        one=np.zeros_like(wrong)
        direct=np.full_like(prev,30000)
        for j in range(u.shape[1]):
            idx=u[:,j]
            a=prev[:,:,idx]
            one |= wrong[:,:,idx] & (idx>=0)
            np.minimum(direct,np.where((idx>=0)&(a>=0),a+w[:,j],30000),out=direct)
        direct[direct==30000]=-1
        two=one.copy()
        for j in range(u.shape[1]):
            idx=u[:,j]
            two |= one[:,:,idx] & (idx>=0)
        err=bad[:,:,v]
        press=(direct!=t[None,1:,:])[:,:,v]
        assert not (press & ~one[:,:,v]).any()
        near=two[:,:,v]
        val=y[:,:,v]
        truth=t[1:,v]
        grapherr=np.add.reduceat(err,starts,axis=2)
        ok=~err[:,h-1:]
        held=ok.all(1)
        early=~err[:,:h].any(1)
        first=np.where(held,101,np.argmax(~ok,1))
        back=(~np.logical_and.accumulate(ok,axis=1)&ok).any(1)
        unchanged=(val[:,-32:]==val[:,-1:]).all(1)&~ok[:,-1]
        end=ok[:,-1]
        all6=ok[:,0].all(0)
        for i,a in enumerate(arms):
            k=buckets["trajectory",a]
            good=ok[i,0]
            moves=ok[i,:-1]!=ok[i,1:]
            k.update(n=len(v),start=count(good),end=count(end[i]),lost=count(good&~end[i]),
               gained=count(~good&end[i]),held=count(held[i]),backlost=count(good&back[i]&~end[i]),
               through=count(early[i]),through_lost=count(early[i]&~end[i]),
               stable_wrong=count(unchanged[i]),low=count((val[i,-1]<truth[-1])&(val[i,-1]>=0)),
               high=count(val[i,-1]>truth[-1]),miss=count(val[i,-1]<0),
               cw=count(moves&ok[i,:-1]),wc=count(moves&ok[i,1:]),ever=count(moves.any(0)),
               graphbad=count(grapherr[i,-1]),heavy=count(grapherr[i,-1]>=np.array(sizes)*.5),
               heavy_err=int(grapherr[i,-1][grapherr[i,-1]>=np.array(sizes)*.5].sum()),
               six=count(all6),six_end=count(all6&end[i]),six_held=count(all6&held[i]),
               six_stuck=count(all6&unchanged[i]),six_returnlost=count(all6&~end[i]&back[i]),
               steps_h=h*len(v),correct_h=h*len(v)-count(err[i,:h]),
               steps100=count(ok[i,1:]),late20=count(ok[i,-20:]))
        for l,r in pairs:
            key=arms[l]+"_"+arms[r]
            common=ok[l,0]&ok[r,0]
            left,endr=end[l],end[r]
            graphgood=(grapherr[l,h-1]==0)&(grapherr[r,h-1]==0)
            gb=np.repeat(graphgood,sizes)
            diff=grapherr[l,-1]-grapherr[r,-1]
            z=buckets["pair",key]
            z.update(n=len(v),common=count(common),left_end=count(left),right_end=count(endr),
                     win=count(diff>0),loss=count(diff<0),tie=count(diff==0),
                     joint_graph=count(graphgood),joint_nodes=count(gb),
                     hgap=count(ok[r,0])-count(ok[l,0]),fgap=count(endr)-count(left))
            for i,prefix in [(l,"l"),(r,"r")]:
                fail=first[i]<101
                ever=back[i]
                tail=common&~end[i]
                z.update({prefix+"_"+k:count(x) for k,x in dict(
                    held=common&held[i],end=common&end[i],never=tail&~ever,relost=tail&ever,
                    broken=common&fail,first5=common&(first[i]<=5),fixedbad=common&unchanged[i],
                    gb_end=gb&end[i],gb_held=gb&held[i],gbroken=graphgood&(grapherr[i,h:]!=0).any(0),
                    first=common&(first[i]<first[r if i==l else l]),
                    tieback=common&fail&(first[l]==first[r])&ever,
                    tieend=common&fail&(first[l]==first[r])&end[i],
                    tied=common&fail&(first[l]==first[r])).items()})
            for b,tag in [(common,"both_ok"),(~ok[l,0]&ok[r,0],"left_bad"),(ok[l,0]&~ok[r,0],"right_bad"),(~ok[l,0]&~ok[r,0],"both_bad")]:
                z.update({tag+"_n":count(b),tag+"_gap":count(b&endr)-count(b&left)})
            for phase,sl,init in [("pre",slice(None,h),np.ones(len(v),bool)),("post",slice(h,None),common)]:
                el,er=err[l,sl],err[r,sl]
                either=el|er
                risk=np.ones_like(either)
                risk[1:]=~np.logical_or.accumulate(either[:-1],axis=0)
                risk &= init
                firstfail=risk&either
                leftfin,rightfin=(~el[-1],~er[-1])
                pl,pr=press[l,sl],press[r,sl]
                eq=np.ones_like(risk)
                for j in range(u.shape[1]):
                    idx=u[v,j]
                    eq &= (idx<0)|(prev[l,sl][:,idx]==prev[r,sl][:,idx])
                k=buckets["exposure",key,phase]
                k.update(n=count(init),opps=count(risk))
                for mask,name in [(~pl&~pr,"clear"),(pl&~pr,"left"),(~pl&pr,"right"),(pl&pr,"both"),
                                  (~near[l,sl]&~near[r,sl],"two_clean")]:
                    q=mask&firstfail
                    at=q.any(0)
                    k.update({name+"_n":count(at),name+"_l":count(q&el&~er),name+"_r":count(q&er&~el),
                        name+"_gap":count(at&rightfin)-count(at&leftfin)})
                for p,e,prefix in [(pl,el,"l"),(pr,er,"r")]:
                    seen=risk&p
                    tick=seen&(np.arange(len(seen))[:,None]==seen.argmax(0))
                    k.update({prefix+"_opps":count(seen),prefix+"_exposed":count(tick),
                              prefix+"_fails":count(tick&e)})
                seen=risk&(pl|pr)
                tick=seen&eq&pl&pr&(np.arange(len(seen))[:,None]==seen.argmax(0))
                k.update(same=count(tick),same_l=count(tick&el),same_r=count(tick&er),same_both=count(tick&el&er))
    for (name,tag,*phase),v in buckets.items():
        if name=="trajectory":
            p=paths[arms.index(tag)]
            r=next(r for r in rows(p/"history.csv") if r["mode"]=="FR")
            assert v["end"]==v["start"]-v["lost"]+v["gained"]==v["start"]-v["cw"]+v["wc"]
            assert v["held"]==int(r["held"]) and v["start"]==int(r["H_ok"])
            assert v["low"]+v["high"]+v["miss"]==v["n"]-v["end"]
            rr=[r for r in rows(p/"rounds.csv") if r["mode"]=="FR"]
            assert int(rr[-1]["correct"])==v["end"] and sum(int(r["correct"]) for r in rr[1:])==v["steps100"]
            put(name,arm=tag,**v)
        elif name=="pair":
            assert v["fgap"]==sum(v[k+"_gap"] for k in ("both_ok","both_bad","left_bad","right_bad"))
            assert v["win"]+v["loss"]+v["tie"]==500
            for x in ("l_","r_"):
                assert v[x+"end"]+v[x+"never"]+v[x+"relost"]==v["common"]
                assert v[x+"broken"]+v[x+"held"]==v["common"]
            put(name,pair=tag,**v)
        else:
            ref=buckets["pair",tag]
            assert sum(v[k+"_gap"] for k in ("clear","left","right","both"))==ref["hgap" if phase[0]=="pre" else "both_ok_gap"]
            put(name,pair=tag,phase=phase[0],**v)
    return tables

def save(results,out):
    out.mkdir(exist_ok=False)
    for name in sorted(set().union(*(d.keys() for d in results))):
        tab=[r for d in results for r in d.get(name,[])]
        with (out/(name+".csv")).open("x",newline="") as f:
            wr=csv.DictWriter(f,fieldnames=list(tab[0]),lineterminator="\n")
            wr.writeheader()
            wr.writerows(tab)
        print(name,len(tab),flush=True)

if __name__=="__main__":
    out=Path(sys.argv[1])
    with ProcessPoolExecutor(max_workers=3) as pool:
        result=list(pool.map(analyse,[(x,s) for x in splits for s in seeds]))
    save(result,out)
