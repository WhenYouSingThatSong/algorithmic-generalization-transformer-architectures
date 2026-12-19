"""Read-only supplementary breakdown after inspecting the primary tables."""
import csv,sys
from pathlib import Path
from collections import defaultdict,Counter
d=Path(sys.argv[1])
def rows(f):
    with (d/f).open() as fp:
        return list(csv.DictReader(fp))
def group(f,fields):
    g=defaultdict(list)
    for r in rows(f):g[tuple(r[k] for k in fields.split())].append(r)
    return g
def counts(q):
    return len(q),len({r['gid'] for r in q}),*(sum(r['M']==r[k] for r in q) for k in ['truth','B1','B2','O'])
raw=group('active.csv','task gid t u v seed sign')
common=[r for g in raw.values() if all(x['ok']=='1' for x in g) for r in g if r['case']=='wrong' and r['moves']=='1']
for task in ['test_id','sparse']:
    for arm in ['C','D1','D2','D3']:
        z=[r for r in common if r['task']==task and r['arm']==arm]
        for down in ['0','1']:
            q=[r for r in z if r['down']==down]
            subset=[r for r in q if len({r['O'],r['B1'],r['B2']})==3]
            print(task,arm,'down='+down,'changed one, all:',*counts(q),'three distinct:',*counts(subset))
            if arm=='D1':
                print('D1 two also one/old/neither:',*[sum(r['M']==r['B2'] and test(r) for r in q) for test in [lambda r:r['B1']==r['B2'],lambda r:r['O']==r['B2'],lambda r:r['B2'] not in (r['B1'],r['O'])]])
paths=group('paths.csv','task gid v u seed left')
for task in ['test_id','sparse']:
    q=[r for g in paths.values() for r in g if r['arm']=='D1' and r['task']==task and r['shared']=='1']
    print(task,'early t distribution',Counter(r['early'] for r in q),'late',Counter(r['late'] for r in q))
    print(task,'at least two effective global updates remaining',[(len(z),sum(int(r['early_both']) for r in z),sum(int(r['late_both']) for r in z)) for z in [[r for r in q if min(int(r['H']),int(r['Halt']))-1-int(r['early'])>=2]]])
    print(task,'events either changed',[(r['seed'],r['gid'],r['left'],r['v'],r['early_both'],r['late_both']) for r in q if r['early_both']!=r['late_both']])
    print(task,'signatures',Counter((r['early_both'],r['late_both']) for r in q))
    print(task,'D1 switches by t',sorted((t,len(rs),sum(int(r['early_both']) for r in rs)) for t,rs in [(tt,[r for r in q if r['early']==tt]) for tt in sorted({r['early'] for r in q})]))
