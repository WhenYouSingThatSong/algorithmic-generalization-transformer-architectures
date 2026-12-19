"""Rebuild an independent count sheet from previous PLAN-016 tables only."""
import csv
from pathlib import Path
from statistics import mean
p=Path.home()/'.codex/worktrees/plan-016/cross-round-information-contract/PLAN-016'
def rows(f):
    with open(f,encoding='utf-8-sig') as s:return list(csv.DictReader(s))
arms=['C','D1','D2','D3']
names=['C · 原版','D1 · 原版','D2 · 逐项屏蔽','D3 · 屏蔽部分下游']
splits=dict(zip(['深度 20','随机稀疏图','同分布测试'],['depth20','sparse','test_id']))
table={}
for r in rows(p/'figures/counts.csv'):
    if r['配置'] in names:
        k=(splits[r['划分']],r['种子'],arms[names.index(r['配置'])])
        assert k not in table
        table[k]=[int(r[x]) for x in ['非源节点数','自由H','自由H+5','自由H+20','自由H+50','自由H+100']]
assert len(table)==84
for r in rows(p/'EXPERIMENT-113/counts.csv'):
    assert table[r['split'],r['seed'],r['arm']]==[int(r[k]) for k in ['nodes','FR_0','FR_5','FR_20','FR_50','FR_100']]
for r in rows(p/'EXPERIMENT-114/settled.csv'):
    if r['group']=='all':
        assert table[r['split'],r['seed'],r['arm']][:2]==[int(r['n']),int(r['end'])]
hashes={(r['arm'],r['seed']):r['sha'] for r in rows('../../PLAN-015-阶段与冲突冻结对照/weights.csv')}
assert len(set(hashes.values()))==28
for r in rows(p/'EXPERIMENT-113/receipts.csv'):
    assert hashes[r['arm'],r['seed']]==r['weight']
with open('prior.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow('split seed arm nodes H H5 H20 H50 H100 sha256'.split())
    for k,v in sorted(table.items()):w.writerow([*k,*v,hashes[k[2],k[1]]])
for split in splits.values():
    for a in arms:
        x=[table[k] for k in sorted(table) if k[0]==split and k[2]==a]
        assert len(x)==7
        print(split,a,x[0][0],*[round(100*mean(r[j]/r[0] for r in x),3) for j in range(1,6)])
