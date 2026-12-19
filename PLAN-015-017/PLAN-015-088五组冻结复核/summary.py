"""Summarize original, eligible, cross-arm common, and clean-control subsets."""
import sys, hashlib, csv, statistics, json, math
from collections import Counter, defaultdict
from pathlib import Path

root = Path(sys.argv[1])
arms = ['C','TF-C','D1','D2','D3']
def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def save(name,rows):
    with (root/name).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def typed(row):
    return {k:(v if k in ('arm','task') else float(v) if k in floats else int(v)) for k,v in row.items()}
def count(rows,test):
    return sum(bool(test(r)) for r in rows)
def yes(a,b,x,y):
    return 'right' if (x,y)==(a,b) else 'follow' if x==y==b else 'keep' if x==y==a else 'reverse' if (x,y)==(b,a) else 'other'
def med(rows,name):
    return round(statistics.median(r[name] for r in rows),8) if rows else ''
floats='phold pfix diff reach_diff gap1 gap2 code reach hidden marginL marginR'.split()
old=Path('tmp/plan015-c-088/bf2/normal.csv')
assert sha(old)=='5d20e61f9861148a34d8955adbd9db7b020b3d2cd002485b8bbf1f2ccaf3e354'
normal=read(root/'normal.csv')
assert [{k:v for k,v in r.items() if k!='arm'} for r in normal if r['arm']=='C']==read(old)
raw=read(root/'events.csv')
groups=defaultdict(dict)
seeds=sorted({int(r['seed']) for r in raw})
assert seeds==[7,42,1234,2024,2025,2026,7777]
for row in raw:
    r=typed(row)
    assert all(math.isfinite(r[k]) for k in floats)
    key=tuple(r[k] for k in ['task','seed','gid','left'])
    g=groups[key]
    assert r['arm'] not in g
    g[r['arm']]=r
    a,b=r['old'],r['new']
    assert abs(a-b)==1
    r['sign']=b-a
    r['up']=int((r['uhold'],r['ufix'])==(r['uold'],r['unew']))
    r['kind']=yes(a,b,r['hold'],r['fix'])
    r['next']=yes(a,b,r['hold2'],r['fix2'])
    r['change']=r['marginR']-r['marginL']
    r['clean']=r['normal']==a and r['normal2']==b
assert len(groups)==1484
buckets=defaultdict(list)
for k,g in groups.items():
    assert set(g)==set(arms)
    assert len({tuple(r[c] for c in 'u v src dst start t old new uold unew'.split()) for r in g.values()})==1
    common=all(r['eligible'] for r in g.values())
    strict=common and all(r['clean'] for r in g.values())
    for arm,r in g.items():
        for label,test in [('all',True),('eligible',r['eligible']),('common',common),('strict',strict)]:
            if test:buckets[r['task'],arm,label].append(r)
def summarize(task,arm,label,seed,sign,rows):
    c=Counter(r['kind'] for r in rows)
    stats=dict(task=task,arm=arm,sample=label,seed=seed,sign=sign,N=len(rows),graphs=len({r['gid'] for r in rows}))
    stats.update({k:c[k] for k in ['right','follow','keep','reverse','other']})
    stats.update(hold_ok=count(rows,lambda r:r['hold']==r['old']),update_ok=count(rows,lambda r:r['fix']==r['new']),
                 up_both=count(rows,lambda r:r['up']),both2=count(rows,lambda r:r['next']=='right'),
                 stay_both=count(rows,lambda r:r['kind']==r['next']=='right'),
                 follow_up=count(rows,lambda r:r['kind']=='follow' and r['up']),
                 follow_up_both2=count(rows,lambda r:r['kind']=='follow' and r['up'] and r['next']=='right'),
                 margin_pos=count(rows,lambda r:r['change']>1e-4),margin_neg=count(rows,lambda r:r['change']< -1e-4))
    stats.update({'median_'+k:med(rows,k) for k in ['marginL','marginR','change','gap1','gap2','hidden','code','reach']})
    return stats
summary=[]
for task in ['test_id2','sparse2','test_id3','sparse3']:
    for arm in arms:
        for label in ['all','eligible','common','strict']:
            rows=buckets[task,arm,label]
            for seed in ['all',*seeds]:
                part=[r for r in rows if seed=='all' or r['seed']==seed]
                for sign in [0,-1,1]:
                    summary.append(summarize(task,arm,label,seed,sign,[r for r in part if sign==0 or sign==r['sign']]))
            if task.endswith('3'):
                assert all(r['hold']==r['fix'] for r in rows)
            if label=='strict':
                q=summary[-24]
                print(task,arm,*[q[a] for a in 'N right follow keep reverse other up_both both2 follow_up follow_up_both2 margin_pos margin_neg median_change'.split()])
save('paired.csv',summary)
updates=defaultdict(dict)
for row in read(root/'updates.csv'):
    r=typed(row)
    key=tuple(r[k] for k in ['task','seed','gid','v','t'])
    assert r['arm'] not in updates[key]
    updates[key][r['arm']]=r
normal_out=[]
for task in ['test_id','sparse']:
    for arm in arms:
        for label in ['eligible','common']:
            sel=[g[arm] for k,g in updates.items() if k[0]==task and arm in g and (label=='eligible' or len(g)==5)]
            for seed in ['all',*seeds]:
                rows=[r for r in sel if seed=='all' or r['seed']==seed]
                stats=dict(task=task,arm=arm,sample=label,seed=seed,N=len(rows),
                           updated=count(rows,lambda r:r['pred']==r['new']),kept=count(rows,lambda r:r['pred']==r['old']))
                normal_out.append(stats)
                if seed=='all' and label=='common':print('normal',task,arm,len(rows),stats['updated'],stats['kept'])
                if label=='eligible' and seed!='all':
                    x,=[a for a in normal if (a['task'],a['arm'],int(a['seed']))==(task,arm,seed)]
                    assert (stats['N'],stats['updated'],stats['kept'])==tuple(int(x[k]) for k in ['N','new','old'])
save('natural.csv',normal_out)
save('identity.csv',[{k:r[k] for k in ['arm','seed','sha']} for r in read(root/'weights.csv')])
paths=sorted(root.glob('*.csv'))
with (root/'receipts.json').open('x') as f:
    json.dump({p.name:dict(sha256=sha(p),rows=len(read(p))) for p in paths},f,indent=2)
