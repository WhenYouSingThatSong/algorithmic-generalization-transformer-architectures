"""Generate per-arm, per-seed comparisons on common and arm-specific data."""
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
import csv,sys,json
d=Path(sys.argv[1])
arms=['C','TF-C','D1','D2','D3']
def read(name):
    with (d/name).open() as f:
        for r in csv.DictReader(f):
            yield {k:(v if k in ('arm','task') else int(v)) for k,v in r.items()}
def save(name,rows):
    if (d/name).exists():
        with (d/name).open() as f:
            assert list(csv.DictReader(f))==[{k:str(v) for k,v in x.items()} for x in rows]
        return
    with (d/name).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def byseed(items):
    yield 'all',items
    for sd in [7,42,1234,2024,2025,2026,7777]:
        yield sd,[r for r in items if r['seed']==sd]
def totals(rows):
    # Equality to old, B1 and B2 overlap when candidates coincide.
    out=dict(n=len(rows),graphs=len({r['gid'] for r in rows}))
    for sym in ['O','B1','B2','R1','R2']:
        out['eq'+sym]=sum(r['M']==r[sym] for r in rows)
    out['new_other']=sum(r['M'] not in (r['O'],r['B1'],r['B2']) for r in rows)
    out['unreachable1']=sum(r['B1']==-1 for r in rows)
    out['unreachable2']=sum(r['B2']==-1 for r in rows)
    out['above143']=sum(max(r['B1'],r['B2'])>=144 for r in rows)
    out['B2_diff_ref']=sum(r['B2']!=r['R2'] for r in rows)
    out['differ']=sum(r['B1']!=r['B2'] for r in rows)
    out['on_diff1']=sum(r['B1']!=r['B2'] and r['M']==r['B1'] for r in rows)
    out['on_diff2']=sum(r['B1']!=r['B2'] and r['M']==r['B2'] for r in rows)
    return out
def layers(rows):
    for label,test in [
        ('all',lambda r:True),
        ('old_eq_1',lambda r:r['O']==r['B1']!=r['B2']),
        ('old_eq_2',lambda r:r['O']==r['B2']!=r['B1']),
        ('1_eq_2',lambda r:r['B1']==r['B2']!=r['O']),
        ('same',lambda r:r['O']==r['B1']==r['B2']),
        ('distinct',lambda r:len({r['O'],r['B1'],r['B2']})==3)]:
        yield label,list(filter(test,rows))
mix=defaultdict(dict)
for r in read('mixed.csv'):
    key=tuple(r[k] for k in ['task','seed','gid','left'])
    assert (r['arm'],r['side']) not in mix[key]
    mix[key][r['arm'],r['side']]=r
assert len(mix)==1484
sel=defaultdict(list)
for key,g in mix.items():
    assert len(g)==10
    good=all(r['eligible'] and r['clean'] for r in g.values())
    for a in arms:
        l,h=g[a,0],g[a,1]
        for scope,ok in [('all',True),('eligible',l['eligible']),('strict',good)]:
            if ok:sel[key[0],a,scope].append((l,h))
events=[]; pair=[]; cases=[]
for (task,arm,sample),pairs in sel.items():
    for seed in ['all',7,42,1234,2024,2025,2026,7777]:
        q=[(l,h) for l,h in pairs if seed=='all' or l['seed']==seed]
        info=dict(task=task,arm=arm,sample=sample,seed=seed)
        stats=dict(**info,n=len(q),graphs=len({l['gid'] for l,h in q}))
        for k in ['M','B1','B2','R1','R2']:
            stats[k+'_right']=sum((l[k],h[k])==(l['old'],l['new']) for l,h in q)
            stats[k+'_keep']=sum(l[k]==h[k]==l['old'] for l,h in q)
            stats[k+'_follow']=sum(l[k]==h[k]==l['new'] for l,h in q)
            stats[k+'_match']=sum(l[k]==l['M'] and h[k]==h['M'] for l,h in q)
        pair.append(stats)
        for sub,rows in layers([r for two in q for r in two]):
            if seed!='all' and sub!='all':continue
            if rows:events.append(dict(**info,subset=sub,**totals(rows)))
        if sample=='strict' and seed=='all':print(task,arm,stats['n'],stats['B1_follow'],stats['B2_right'],stats['B2_keep'],stats['B2_match'])
    if arm=='D1' and sample=='strict':
        for l,h in pairs:
            if l['seed']==7 and l['new']==l['old']-1 and task.endswith('2'):
                g=mix[task,l['seed'],l['gid'],l['left']]
                if l['p']!=l['source'] and l['dp']+l['edge']==l['u1'] and h['dp']+h['edge']==h['u1'] and l['M']==l['old'] and h['M']==l['new']:
                    assert l['u1']+l['wuv']==l['old'] and h['u1']+h['wuv']==l['new']
                    cases.extend(g.values())
save('exact_pair.csv',pair)
save('exact_sides.csv',events)
save('examples.csv',cases)
updates=defaultdict(dict)
for r in read('progress.csv'):
    key=tuple(r[k] for k in ['task','seed','gid','t','v'])
    assert r['arm'] not in updates[key]
    updates[key][r['arm']]=r
sets=defaultdict(list)
for key,g in updates.items():
    assert len(g)==5 and len({(r['R0'],r['R1'],r['R2']) for r in g.values()})==1
    common=all(r['selected'] for r in g.values())
    represented=all(r['B1']==r['R1'] and r['B2']==r['R2'] for r in g.values())
    for a,r in g.items():
        diff=r['R1']!=r['R2']
        for scope,ok in [('all',True),('refdiff',diff),('refdiff_finite',diff and r['R1']>=0),('selected',r['selected']),('shared',common),('shared_diff',common and diff),('aligned_diff',common and diff and represented)]:
            if ok:sets[r['task'],a,scope].append(r)
prog=[]
for (task,a,sample),rs in sets.items():
    for sd,q in byseed(rs):
        for sub,rr in layers(q):
            if sd!='all' and sub!='all':continue
            if rr:prog.append(dict(task=task,arm=a,sample=sample,seed=sd,subset=sub,**totals(rr)))
        if sd=='all' and a=='D1':
            z=totals(q)
            print('normal',task,sample,*[z[k] for k in ['n','eqR1','differ','on_diff1','on_diff2','above143']])
save('exact_normal.csv',prog)
files=sorted(d.glob('*.csv'))
with (d/'exact_receipts.json').open('x') as f:
    json.dump({p.name:dict(sha256=sha256(p.read_bytes()).hexdigest(),rows=len(p.read_bytes().splitlines())-1) for p in files if p.name!='weights.csv'},f,indent=2)
