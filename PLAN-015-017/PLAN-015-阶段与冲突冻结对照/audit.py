"""Collect paired results per seed. No checkpoint loads."""
import sys,csv,json,hashlib,statistics
from pathlib import Path
from collections import defaultdict,Counter
p=Path(sys.argv[1])
arms=['C','D1','D2','D3']
seeds=[7,42,1234,2024,2025,2026,7777]
def read(path):
    with path.open() as f:return list(csv.DictReader(f))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(name,rows):
    with (p/name).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
def parse(r):
    def conv(v):
        try:return int(v)
        except ValueError:
            try:return float(v)
            except ValueError:return v
    return {k:conv(v) for k,v in r.items()}
def med(items):
    q=list(items)
    return round(statistics.median(q),5) if q else ''
def base(rows):return dict(n=len(rows),graphs=len({r['gid'] for r in rows}))
def parts(q):
    yield 'all',q
    for arm in arms:
        sub=[r for r in q if r['arm']==arm]
        yield arm,sub
def seeded(q):
    yield 'all',q
    for sd in seeds:yield sd,[r for r in q if r['seed']==sd]
def cnt(q,f):return sum(bool(f(r)) for r in q)
def conflict(rows):
    return dict(**base(rows),true=cnt(rows,lambda r:r['M']==r['truth']),two=cnt(rows,lambda r:r['M']==r['B2']),
        one=cnt(rows,lambda r:r['M']==r['B1']),keep=cnt(rows,lambda r:r['M']==r['O']),
        other=cnt(rows,lambda r:r['M'] not in [r['truth'],r['B2'],r['B1'],r['O']]),
        differ=cnt(rows,lambda r:r['B2']!=r['B1']),u_ok=cnt(rows,lambda r:r['u1']==r['goal_u']),
        true_next=cnt(rows,lambda r:r['M2']==r['two']),u_ok_next=cnt(rows,lambda r:r['u2']==r['goal_u2']),
        lost=sum(r['new_wrong'] for r in rows),siblings=sum(r['other_kids'] for r in rows),
        median_swap=med(r['donor_h'] for r in rows),median_hidden=med(r['delta_h'] for r in rows),
        margin=med(r['log2']-r['log1'] for r in rows if r['log2']!='' and r['log1']!=''),
        to_two=cnt(rows,lambda r:r['refM']!=r['B2'] and r['M']==r['B2']),
        lost_true=cnt(rows,lambda r:r['refM']==r['truth'] and r['M']!=r['truth']))
def groups(file,key,size):
    raw=read(p/file)
    g=defaultdict(list)
    for r in map(parse,raw):g[tuple(r[c] for c in key.split())].append(r)
    assert all(len(v)==size for v in g.values())
    return g
expected={(r['arm'],r['seed']):r['sha'] for r in read(p.parent.parent/'plan015-review088-v1/run01/weights.csv') if r['arm'] in arms}
assert len(expected)==28 and expected=={(r['arm'],r['seed']):r['sha'] for r in read(p/'weights.csv')}
a=groups('active.csv','task seed gid t v u sign',12)
assert len(a)==170*7
A=defaultdict(list)
audit=[]
for key,g in a.items():
    by={(r['arm'],r['case']):r for r in g}
    assert len(by)==12
    common=all(r['ok'] for r in g)
    for arm in arms:
        orig,same,bad=[by[arm,c] for c in ['u','same','wrong']]
        if orig['ok']:
            assert same['du']==same['dd'] and bad['dd']-bad['du']==bad['sign']
            if orig['logical']:assert len({bad['B1'],bad['B2'],bad['O'],bad['truth']})==4
        for r in (orig,same,bad):
            r['refM']=orig['M']
            r['sameM']=same['M']
            r['shared']=int(common)
            if r['logical']:audit.append(r)
            for group,yes in [('all',True),('down',r['down'] and common),('distinct',r['logical'] and common),
                ('own_distinct',r['logical'] and r['ok']),('distinct+1',r['logical'] and common and r['sign']==1),
                ('distinct-1',r['logical'] and common and r['sign']==-1),('down_moved',common and r['down'] and r['moves']),
                ('hold',common and not r['down'])]:
                if yes:A[(r['task'],arm,group,r['case'])].append(r)
summary=[]
for (task,arm,sub,case),rows in A.items():
    for seed,q in seeded(rows):
        if seed!='all' and sub not in ['distinct','down','own_distinct']:continue
        summary.append(dict(task=task,arm=arm,sample=sub,case=case,seed=seed,**conflict(q)))
save('advance.csv',summary);save('distinct.csv',audit)
b=groups('timing.csv','task seed gid v u left',16)
assert len(b)==67*2*7
B=defaultdict(list)
details=[]
for key,g in b.items():
    shared=all(r['ok'] and r['clean'] for r in g)
    local=all(r['ok'] for r in g)
    for arm,q in parts(g):
        if arm=='all':continue
        q=sorted(q,key=lambda r:(r['t'],r['side']))
        orig=q[0]
        assert [r['side'] for r in q]==[0,1,0,1]
        assert orig['early']<min(orig['H'],orig['Halt'])-1
        ok=all(r['ok'] and r['clean'] for r in q)
        item={k:orig[k] for k in 'task arm seed gid v u left sign first early late H Halt old new'.split()}
        item.update(shared=int(shared),ok=int(ok))
        for time,(l,r) in [('early',q[:2]),('late',q[2:])]:
            assert l['t']==r['t']==orig[time]
            a,z=orig['old'],orig['new']
            if ok:assert (l['B1'],r['B1'],l['B2'],r['B2'])==(z,z,a,z)
            for k,y in [('hold',l),('update',r)]:
                for field in ['M','M2','u1','clean_v1','clean_v2','delta_h']:
                    item[time+'_'+k+'_'+field]=y[field]
            item[time+'_swap']=l['donor_h']
            item[time+'_swing']=round((r['lognew']-r['logold'])-(l['lognew']-l['logold']),6)
            item[time+'_both']=int(l['M']==a and r['M']==z)
            item[time+'_up']=int(l['u1']==l['goal_u'] and r['u1']==r['goal_u'])
            item[time+'_both2']=int(l['M2']==a and r['M2']==z)
        details.append(item)
        for sample,include in [('all',True),('own',ok),('local',local),('shared',shared),('first',shared and orig['first']),
            ('+1',shared and orig['sign']==1),('-1',shared and orig['sign']==-1)]:
            if include:B[(orig['task'],arm,sample)].append(item)
def timing(q):
    z=base(q)
    for t in ['early','late']:
        for k in ['both','up','both2']:z[t+'_'+k]=sum(r[t+'_'+k] for r in q)
        for k in ['swap','swing','hold_delta_h','update_delta_h']:z[t+'_'+k]=med(r[t+'_'+k] for r in q)
        z[t+'_hold']=sum(r[t+'_hold_M']==r['old'] for r in q)
        z[t+'_update']=sum(r[t+'_update_M']==r['new'] for r in q)
        z[t+'_clean2']=sum(r[t+'_hold_clean_v2']==r['old'] and r[t+'_update_clean_v2']==r['new'] for r in q)
    for x,y in [(0,0),(0,1),(1,0),(1,1)]:
        z[f'switch{x}{y}']=sum(r['early_both']==x and r['late_both']==y for r in q)
    return z
table=[]
for (task,arm,sub),rows in B.items():
    for seed,q in seeded(rows):
        if seed!='all' and sub not in ['own','shared']:continue
        table.append(dict(task=task,arm=arm,sample=sub,seed=seed,**timing(q)))
save('early_late.csv',table);save('paths.csv',details)
for r in summary:
    if r['case']=='wrong' and r['sample']=='distinct' and r['seed']=='all':print('A',*(r[k] for k in 'task arm n graphs true one two keep other true_next'.split()))
for r in table:
    if r['sample']=='shared' and r['seed']=='all':print('B',*(r[k] for k in 'task arm n graphs early_both late_both switch01 switch10'.split()))
with (p/'integrity.json').open('x') as f:
    json.dump({x.name:dict(sha256=digest(x),rows=len(read(x))) for x in sorted(p.glob('*.csv'))},f,indent=2)
