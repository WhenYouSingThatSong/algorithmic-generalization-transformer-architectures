"""No model imports. Read old and new GPU free-run trajectories matched by graph and time."""
from pathlib import Path
from contextlib import ExitStack
import json,csv,sys,hashlib
import numpy as np
Q=Path(__file__).resolve().parent
R=Path("tmp/plan016-arch110-v1")
B=Path("PLAN-014/results-frozen-h100")
T=Path("tmp/plan014-frozen-h100-v1")
seeds=(42,1234,7,2024,2025,2026,7777)
arms=("C2","D2","C4","D4")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(p,h):
    assert sha(p)==h,p
def read(p):return json.loads(p.read_text())
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))

pins=read(B/"manifest.json")["files"]
for f in ("cases-done.json","spec.json","points.csv","sparse-index.csv","depth20-index.csv"):
    check(B/f,pins[f])
receipt=read(B/"cases-done.json")
spec=read(B/"spec.json")
check(B/"spec.json",receipt["spec"])
check(R/"counts.csv","5a6f3ece1adfe158f69881e659006d2ceeb78590afe809f7e4aa2186c05c93ff")
check(R/"receipts.csv","57225c911d1e4f63d87515cf35505308c2ff1814cb0eaeb63bc7b141b648f31e")
trained={(x["arm"],int(x["seed"])):x["weight"] for x in rows(R/"receipts.csv")}
old={(x["split"],int(x["seed"]),x["case"],int(x["offset"])):int(x["correct"]) for x in rows(B/"points.csv") if x["mode"]=="FR"}
new={(x["split"],int(x["seed"]),x["arm"],k):int(x[f"FR_{k}"]) for x in rows(R/"counts.csv") for k in (0,5,20,50,100)}

def record(sp,sd,a):
    arm=a[0]
    if a[1]=="2":
        key=f"{arm}-{sd}-{sp}/FR.npz"
        p=T/"cases"/key
        check(p,receipt["files"][key])
        w=spec["pins"][f"{arm}-{sd}"]["weight"]
    else:
        root=R/"runs"/f"{arm}-short-{sd}"
        ev=read(root/"evaluated.json")
        w=ev["checkpoint"]
        assert w==trained[arm,sd]
        p=root/sp/"FR.npz"
        done=p.parent/"done.json"
        check(done,next(x["receipt"] for x in ev["results"] if x["split"]==sp))
        assert read(done)["checkpoint"]==w
        check(p,read(done)["files"]["FR.npz"])
    return p,dict(split=sp,seed=sd,arm=a,weight=w,trajectory=sha(p))

def graphs(split):
    with np.load(Path("tmp/plan014-stage1-wide-cache")/(split+".npz")) as z:
        meta=json.loads(str(z["meta"]))
        data={}
        digest=hashlib.sha256()
        for field in ("index","neighbors","weights","distance","parent_bits"):
            x=data[field]=z[field]
            digest.update(str((field,x.dtype.str,x.shape)).encode())
            digest.update(memoryview(x).cast("B"))
    assert digest.hexdigest()==meta["payload_sha256"]==spec["payloads"][split]
    keys=rows(B/(split+"-index.csv"))
    assert len(keys)==len(data["index"])==500
    for i,row in enumerate(keys):
        start,label,n,s,b,h=map(int,data["index"][i,:6])
        key=str(meta["seed_start"]+i)
        assert [int(row[k]) for k in ("graph","H","source","n","b")]==[int(key),h,s,n,b]
        u=data["neighbors"][start:start+n].astype(int)
        w=data["weights"][start:start+n].astype(int)
        d=data["distance"][label+h*n:label+(h+1)*n].astype(int)
        assert d[s]==b and (d>=0).all()
        yield key,h,s,u,w,d

def run(sp,sd,gs,smoke):
    src=[]
    yy=[];uu=[];ww=[];ii=[];dd=[]
    with ExitStack() as stack:
        db=[]
        for a in arms:
            p,r=record(sp,sd,a)
            src.append(r)
            z=stack.enter_context(np.load(p))
            assert len(z.files)==500 and set(z.files)==set(x[0] for x in gs)
            db.append(z)
        offset=0
        for key,h,s,u,w,d in (gs[:12] if smoke else gs):
            x=np.stack([z[key] for z in db])
            assert x.shape==(4,h+100,len(d),3)
            x=x[:,h-1:]
            y=np.where(x[:,:,:,1],x[:,:,:,0].astype(np.int16),-1)
            y[:,:,s]=d[s]
            yy.append(y);uu.append(np.where(u<0,-1,u+offset));ww.append(w);dd.append(d)
            ii.extend(i+offset for i in range(len(d)) if i!=s)
            offset+=len(d)
    ids=np.array(ii)
    u=np.concatenate(uu)[ids];w=np.concatenate(ww)[ids].astype(np.int16)
    d=np.concatenate(dd).astype(np.int16)
    truth=d[ids]
    all_y=np.concatenate(yy,axis=2)
    del yy
    y=all_y[:,:,ids]
    ok=y==truth
    if not smoke:
        assert len(ids)==dict(sparse=11230,depth20=46618)[sp]
        for i,a in enumerate(arms):
            for k in (0,5,20,50,100):
                assert int(ok[i,k].sum())==(old if i<2 else new)[sp,sd,a[0],k],(sp,sd,a,k)
    # Forecast with hard visible distances at H..H+99. Never use the endpoint twice.
    rec=np.full_like(y[:,:100],10000)
    upstream=np.zeros_like(rec,dtype=bool)
    for j in range(u.shape[1]):
        valid=u[:,j]>=0
        prev=all_y[:,:100,u[:,j]]
        upstream |= valid & (prev!=d[u[:,j]])
        rec=np.minimum(rec,np.where(valid&(prev>=0),prev+w[:,j],10000))
    rec[rec==10000]=-1
    bad=rec!=truth
    assert not (bad&~upstream).any()
    hit=rec==y[:,1:]
    loss=ok[:,:-1]&~ok[:,1:]
    recover=~ok[:,:-1]&ok[:,1:]
    initial=ok[:,0];final=ok[:,-1]
    lost=initial&loss.any(1)
    late=~initial&recover.any(1)
    back=lost&recover.any(1)
    again=back&(loss.sum(1)>=2)
    relapse=late&loss.any(1)
    first=lost[:,None,:]&loss&(np.cumsum(loss,axis=1)==1)
    assert np.array_equal(first.sum(1),lost)
    nodes=[];pairs=[]
    for i,a in enumerate(arms):
        row=dict(split=sp,seed=sd,arm=a,n=len(ids))
        def count(**kw):row.update({k:int(v.sum()) for k,v in kw.items()})
        h=initial[i];end=final[i];f=first[i]
        count(h=h,end=end,never_lost=h&~lost[i],lost=lost[i],back=back[i],again=again[i],
              lost_final=h&~end,lost_back_final=lost[i]&end,
              never_right=~h&~late[i],late=late[i],late_stay=late[i]&~relapse[i],
              late_again_end=relapse[i]&end,late_again_wrong=relapse[i]&~end,late_end=~h&end,
              first_clear=f&~upstream[i],first_safe=f&upstream[i]&~bad[i],
              first_bad_other=f&bad[i]&~hit[i],first_bad_hit=f&bad[i]&hit[i],
              opportunities=ok[i,:100]&bad[i],follow=loss[i]&bad[i]&hit[i],
              missed_first=f&(y[i,1:]<0))
        for k in (5,20,50):
            count(**{f"late{k}":~h&ok[i,1:k+1].any(0),f"lost{k}":h&(~ok[i,1:k+1]).any(0)})
        assert row["end"]==row["h"]-row["lost_final"]+row["late_end"]
        assert sum(row["first_"+s] for s in ("clear","safe","bad_other","bad_hit"))==row["lost"]
        nodes.append(row)
    for i,j in ((0,1),(2,3),(1,3),(0,2)):
        r=dict(split=sp,seed=sd,a=arms[i],b=arms[j],n=len(ids))
        for tag,x,z in (("cc",1,1),("ww",0,0),("cw",1,0),("wc",0,1)):
            g=(initial[i]==x)&(initial[j]==z)
            r[tag]=int(g.sum())
            for c,idx in (("a",i),("b",j)):
                for k,v in dict(end=final,lost=lost,late=late,back=back,again=again,relapse=relapse).items():
                    if (k in ("lost","back","again") and tag!="cc") or (k in ("late","relapse") and tag!="ww"):continue
                    r[f"{tag}_{c}_{k}"]=int((g&v[idx]).sum())
        exposure=ok[i,:100]&ok[j,:100]&bad[i]&(rec[i]==rec[j])
        unbroken=exposure&np.logical_and.accumulate(ok[i,:100]&ok[j,:100],axis=0)
        for tag,g in (("same",exposure),("first",unbroken&(np.cumsum(unbroken,axis=0)==1))):
            r[tag]=int(g.sum())
            for c,idx in (("a",i),("b",j)):
                r[tag+"_"+c+"_keep"]=int((g&ok[idx,1:]).sum())
                r[tag+"_"+c+"_follow"]=int((g&hit[idx]).sum())
        pairs.append(r)
    return nodes,pairs,src

if __name__=="__main__":
    assert __debug__ and sys.argv[1] in ("check","full")
    smoke=sys.argv[1]=="check"
    obs=[[],[],[]]
    for sp in ("sparse","depth20"):
        gs=list(graphs(sp))
        for sd in (seeds[:1] if smoke else seeds):
            for out,r in zip(obs,run(sp,sd,gs,smoke)):out.extend(r)
            print(sp,sd,"OK",flush=True)
    if not smoke:
        for name,items in zip(("nodes","pairs","sources"),obs):
            assert len(items)==56
            with (Q/(name+".csv")).open("x",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator="\n")
                writer.writeheader()
                writer.writerows(items)
    print("FINISHED",flush=True)
