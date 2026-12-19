"""在服务器算法仓库根目录运行。只读已有 NumPy 轨迹和参考缓存，不加载模型。

D 表示 D1。to H 从各节点首次达到参考终值开始，after H 从图的 H 开始。
counts 依次为起点双方都对、两侧各自遇到危险、同一时刻读数相同且危险、
该子集两侧各自下一轮答错。计数跨种子合计，百分比按种子等权。
"""
from pathlib import Path
import json, numpy as np
root = Path("tmp")
seeds = [42,1234,7,2024,2025,2026,7777]
cache = np.load(root / "plan014-stage1-wide-cache/sparse.npz")
ids = cache["index"].astype(int)
dist, nb, w = (cache[k].astype(int) for k in ["distance","neighbors","weights"])
seed0 = json.loads(str(cache["meta"]))["seed_start"]
def trace(name, seed):
    if name == "D3":
        return root / f"plan016-supervision113-v2/runs/D3-short-{seed}/sparse/FR.npz"
    return root / f"plan014-frozen-h100-v1/cases/{name}-{seed}-sparse/FR.npz"

def count(pred,truth,first,edges,cost,source,base):
    # 同一节点，从双方都对开始，首次任一方改错的那次更新仍计入。
    m,t,n = pred.shape[:3]
    valid = np.arange(n) != source
    val = np.where(pred[...,1] > 0, pred[...,0].astype(int), 9000).astype(int)
    val[:,:,source] = base
    ok = val == truth
    before = np.arange(t)[:,None] < first
    initial = ok[:,first,np.arange(n)].all(0) & valid
    window = np.logical_and.accumulate(ok.all(0) | before,axis=0)[:-1] & valid & ~before[:-1]
    weight = np.where(cost>0,cost,10000)
    assert ((truth[edges]+weight).min(-1)[valid] == truth[valid]).all()
    inputs = val[:,:-1,edges]
    wrong = ((inputs+weight).min(-1) != truth) & window
    # 首次任一方遇到危险读数时，检查双方所有直接入邻居的整数读数。
    same = ((inputs[0] == inputs[1]) | (cost==0)).all(-1)
    event = wrong.any(0)
    j = event.argmax(0)
    match = event.any(0) & (same & wrong.all(0))[j,np.arange(n)]
    lost = ~ok[:,1:][:,j,np.arange(n)]
    return np.array([initial.sum(),*wrong.any(1).sum(1),match.sum(),*(lost&match).sum(1)])
for arm in ["D","D3"]:
    counts = []
    for seed in seeds:
        z = np.zeros((2,6),int)
        with np.load(trace("C",seed)) as a, np.load(trace(arm,seed)) as b:
            for i,(u,l,n,src,base,h,*_) in enumerate(ids):
                key = str(i+seed0)
                pred = np.stack([a[key],b[key]])
                ref = dist[l:l+(h+1)*n].reshape(h+1,n)[1:]
                first = (ref == ref[-1]).argmax(0)
                assert ((ref==ref[-1]) == (np.arange(h)[:,None]>=first)).all()
                args = (nb[u:u+n],w[u:u+n],src,base)
                z[0] += count(pred[:,:h],ref[-1],first,*args)
                z[1] += count(pred[:,h-1:h+100],ref[-1],np.zeros(n,int),*args)
        counts.append(z)
    for name,a in zip(["to H","after H"],np.stack(counts,axis=1)):
        print(arm,name,"counts",a.sum(0))
        for desc,rates in [("exposure",a[:,1:3]/a[:,0:1]),("same input, then wrong",a[:,4:6]/a[:,3:4])]:
            print(desc, (100*rates.mean(0)).round(3), "lower",sum(rates[:,1]<rates[:,0]),"ties",sum(rates[:,1]==rates[:,0]))
