"""Run python -B verify88.py locally. Optional: give the server output directory for all CSVs."""
import ast, csv, hashlib, sys
from pathlib import Path
from collections import Counter
d=Path(__file__).resolve().parent
assert __debug__
def rows(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
for line in (d/'scripts.txt').read_text().splitlines():
    h,n=line.split()
    assert digest(d/n)==h,n
    ast.parse((d/n).read_text(encoding='utf8'))
assert len((d/'scripts.txt').read_text().splitlines())==6
n=0
for f in d.glob('*/checksums.txt'):
    for line in f.read_text().splitlines():
        name,N,h=line.split()
        p=f.parent/name
        if not p.exists():
            assert str(p.relative_to(d).as_posix()) in ('bf2/events.csv','natural/events.csv','summary/sparse.csv')
            if len(sys.argv)<2:continue
            p=Path(sys.argv[1])/p.relative_to(d)
        assert digest(p)==h and len(rows(p))==int(N),p
        n+=1
assert n==(18 if len(sys.argv)<2 else 21)
def select(file,**kw):
    return [r for r in rows(d/(file+'.csv')) if all(r[k]==str(v) for k,v in kw.items())]
def total(s,k):
    return sum(int(r[k]) for r in s)
for r in select('../EXPERIMENT-087/graph/local',stage='hold',exposed=1):
    a,=select('natural/strata',task=r['task'],signal='prior',label=r['local'],variable='all')
    assert (r['N'],r['copied'],r['ok'])==(a['N'],a['follow'],a['keep'])
for lab in ['consistent','conflict']:
    base,=select('natural/strata',task='sparse',signal='prior',label=lab,variable='all')
    for S in [select('summary/confidence',prior=lab)]+[select('natural/strata',task='sparse',signal='prior',label=lab,variable=k)
               for k in ['seed','gid','phase','delta','history','prior_current','clean3']]:
        assert all(total(S,k)==int(base[k]) for k in ['N','follow','keep','other'])
for file in ['dag2','bf2']:
    for a in select(file+'/paired',subset='any'):
        assert sum(int(a[k]) for k in ['select','reverse','stay','follow','other'])==int(a['eligible'])
        for arm in ['hold','fix','normal','both']:
            r,=select(file+'/arms',task=a['task'],seed=a['seed'],arm=arm,subset='eligible')
            assert sum(int(r[k]) for k in ['old','new','other'])==int(r['N'])==int(a['eligible'])
        if a['seed']=='all':continue
        if file=='dag2':
            s=select('dag2/events',seed=a['seed'],eligible=1)
            assert sum(e['hold']==e['old'] and e['fix']==e['new'] for e in s)==int(a['select'])
        else:
            r,=select('summary/bf',seed=a['seed'],task=a['task'])
            assert (r['both_follow'],r['both_select'],r['upstream'])==(a['follow'],a['select'],a['u_correct_both'])
            if r['task'].endswith('3'):assert r['same']==r['N']
for task in ('test_id','sparse'):
    s=select('bf2/normal',task=task)
    print(task,'ordinary revision',total(s,'new'),total(s,'N'))
s=select('dag2/on_time')
assert all(e['after']==e['truth'] and e['before']=='24' and e['parents_ok']=='1' for e in s)
z=Counter((e['gid'],e['stage']) for e in select('dag2/events') if e['hold']==e['old'] and e['fix']==e['new'])
assert sum(z.values())==25 and len(z)==24
for task in ['DAG','depth20','sparse']:
    for role in ['keep','fix','due']:
        s=select('natural/normal',task=task,role=role)
        print(task,role,total(s,'ok'),total(s,'N'))
print('PASS 6 scripts and',n,'CSV tables, prior labels, matched counts and controls')
