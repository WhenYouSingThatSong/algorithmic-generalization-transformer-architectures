from pathlib import Path
import csv,hashlib
from collections import defaultdict
D=Path(__file__).resolve().parent
out=D/'follow'
out.mkdir()
def read(f):
    with (D/f).open() as s:return list(csv.DictReader(s))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def v(r,k):return int(r[k])
def vec(r,k):return list(map(int,r[k].split()))
tables=defaultdict(list)
def put(k,**r):tables[k].append(r)
for d in ['base','head','switch','matched','end']:
    for line in (D/d/'checksums.txt').read_text().splitlines():
        f,n,h=line.split()
        assert sha(D/d/f)==h
        assert len(read(d+'/'+f))==int(n)
rows=read('base/episodes.csv')
for kind in ['all','first1','main','restart','clean','any4']:
    group=[]
    for r in rows:
        t=v(r,'t');p=vec(r,'pred');y=vec(r,'truth')
        hit=[a==b for a,b in zip(y,p)]
        if kind=='first1' and t!=1:continue
        if kind=='main' and r['kind']!='main':continue
        if kind=='clean' and r['kind']!='clean':continue
        if kind in ['restart','any4']:
            if kind=='restart' and t>3:continue
            t=next((u for u in range(4,29) if all(hit[u-4:u-1]) and not hit[u-1] and p[u-1] not in y[u-2:u+1]),0)
            if not t:continue
        group.append((t,hit))
    step=[a[t:] for t,a in group if t<=28]
    put('coverage',kind=kind,N=len(group),observed=len(step),back=sum(s[0] for s in step),three=sum(all(s[:3]) for s in step),
        end=sum(h[-1] for t,h in group),hits31=sum(h[-2] for t,h in group))
cases=read('matched/cases.csv')
for role in ['id','peer']:
    for mode in dict.fromkeys(r['mode'] for r in cases):
        sub=[r for r in cases if r['mode']==mode and r['role']==role]
        assert len(sub)==694
        for group in ['all','back','miss']:
            ss=[r for r in sub if group=='all' or (group=='back')==bool(v(r,'back'))]
            key='prefix' if 'prefix' in mode else 'mult' if 'mult' in mode else 'both' if mode=='full' else 'old'
            z=[r for r in ss if r['pred']==r[key]]
            def follow(r,k):return v(r,'next_pred')==(v(r,k)*v(r,'next_m')+1)%11
            put('persistence',role=role,mode=mode,group=group,N=len(ss),key=key,hit=len(z),
                continues=sum(follow(r,key) for r in z),original_path=sum(follow(r,'old') for r in z),
                unrelated=sum(not follow(r,'old') and not follow(r,key) for r in z))
            if mode in ['prefix','mult','full'] and group=='all':
                for r in ss:put('individual',role=role,pair=r['pair'],mode=mode,hit=int(r['pred']==r[key]),
                    second=int(follow(r,key)),old=int(follow(r,'old')))
# Quantify how much of each next-step change survives vs the original next-two prediction
for role in ['id','peer']:
    bymode={m:{r['pair']:r for r in cases if r['role']==role and r['mode']==m} for m in ['prefix','mult','original','full']}
    for m in ['prefix','mult','full']:
        key=m if m!='full' else 'both'
        s=[(r,bymode['original'][j]) for j,r in bymode[m].items() if r['pred']==r[key]]
        for label in ['all','back']:
            q=[(r,b) for r,b in s if label=='all' or v(r,'back')]
            put('compare',role=role,mode=m,group=label,N=len(q),
                change1=sum(r['pred']!=b['pred'] for r,b in q),change2=sum(r['next_pred']!=b['next_pred'] for r,b in q),
                new2=sum(follow(r,key) and not follow(b,key) for r,b in q),
                old2=sum(follow(r,'old') and not follow(b,'old') for r,b in q))
# Independent frequency check of the last round and the late deviations
for r in read('end/cases.csv'):
    e=rows[v(r,'i')];p=vec(e,'pred')
    if r['mode']=='native':assert [v(r,k) for k in ('p31','p32','after31')]==[p[30],p[31],p[31]]
    assert v(r,'truth')==vec(e,'truth')[-1]
for r in read('head/raw.csv'):
    if r['mode']=='native' and r['role']=='id' and r['shift']=='0':
        e=rows[v(r,'i')]
        assert v(r,'pred')==vec(e,'pred')[v(r,'t')-1]
with (out/'checksums.txt').open('x') as log:
    for k,arr in tables.items():
        f=out/(k+'.csv')
        with f.open('x',newline='') as z:
            w=csv.DictWriter(z,fieldnames=list(arr[0]),lineterminator='\n')
            w.writeheader();w.writerows(arr)
        print(f.name,len(arr),sha(f),file=log)
print('PASS server tables, composition and terminal replay')
print((out/'checksums.txt').read_text())
