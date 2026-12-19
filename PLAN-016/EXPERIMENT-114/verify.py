"""Offline checks and paired results. Rates use equal weight per seed."""
from pathlib import Path
from statistics import mean
import csv
Q=Path(__file__).resolve().parent
seeds=(42,1234,7,2024,2025,2026,7777)
arms=['C','D1','D3']
def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def num(row,key):return int(row[key])
def show(name,vs):
    assert all(len(v)==7 for v in vs)
    def cmp(a,b):
        return '/'.join(map(str,[sum(x>y for x,y in zip(a,b)),sum(x==y for x,y in zip(a,b)),sum(x<y for x,y in zip(a,b))]))
    print(name, *(round(mean(r),3) for r in vs),'vsD1',cmp(vs[2],vs[1]),'vsC',cmp(vs[2],vs[0]))

baseline={}
for i in (105,113):
    for r in read(Q.parent/f'EXPERIMENT-{i}'/'counts.csv'):
        if r['hold']=='short':
            arm='D1' if r['arm']=='D' else r['arm']
            baseline[r['split'],int(r['seed']),arm]=int(r['FR_0'])
nat=read(Q/'natural.csv')
assert len(nat)==420
for sp in ['sparse','depth20']:
    print(sp)
    buckets={(r['phase'],r['part'],r['arm'],int(r['seed'])):r for r in nat if r['split']==sp}
    assert len(buckets)==210
    for a in arms:
        for s in seeds:
            r=buckets['H','all',a,s]
            assert num(r,'right')==baseline[sp,s,a]
            assert num(r,'n')==num(r,'right')+num(r,'continued')+num(r,'first')+num(r,'relapse')
            assert num(r,'right')==num(r,'prior')-num(r,'first')-num(r,'relapse')+num(r,'recovered')
    for phase,part in [('H','all'),('H','both_prior')]+[(p,k) for p in ['natural_all','natural_common'] for k in ['hold','down1','downMore','new']]:
        rv=[[buckets[phase,part,a,s] for s in seeds] for a in arms]
        n=sum(num(r,'n') for r in rv[0])
        assert all([r['n'] for r in rs]==[r['n'] for r in rv[0]] for rs in rv)
        for key in (['right','prior','perfect','continued','first','relapse','recovered','recovery_rate'] if phase=='H' and part=='all' else ['right','old'] if part.startswith('down') else ['right']):
            v=[[100*num(r,'recovered')/(num(r,'n')-num(r,'prior')) if key=='recovery_rate' else 100*num(r,key)/num(r,'n') for r in rs] for rs in rv]
            show(f'{phase}-{part} {key} {n}',v)
    p=read(Q/f'probe_{sp}.csv')
    index={(int(r['seed']),r['kind'],r['part'],r['mode']):r for r in p}
    assert len(index)==len(p)
    for (s,k,g,m),r in index.items():
        ref=index[s,k,g,'intact']
        assert r['n']==ref['n']
        for a in arms:
            assert num(r,a+'_right')-num(ref,a+'_right')==num(r,a+'_gain')-num(r,a+'_lost')
            if k=='reject1':assert r[a+'_right']==r[a+'_old']
    for k in ['reject1','accept1','acceptMore']:
        for g in (['common','all','recent','stable','other'] if k=='reject1' else ['common','all']):
            for m in ['intact','self','in','clean','L1A','L1V','L2A','L2V']:
                rr=[index[s,k,g,m] for s in seeds if (s,k,g,m) in index]
                if not rr:continue
                assert len(rr)==7
                if m=='intact' and g=='common' and k=='reject1':
                    for s in seeds:
                        assert sum(num(index[s,k,x,m],'n') for x in ['recent','stable','other'])==num(index[s,k,g,m],'n')
                if g=='all' and m!='intact':continue
                for key in (['right','old'] if k!='reject1' and m=='intact' else ['right']):
                    v=[[100*num(r,a+'_'+key)/num(r,'n') for r in rr] for a in arms]
                    show(f"{k}-{g}-{m} {key} {sum(num(r,'n') for r in rr)}",v)
                    if g=='common' and m!='intact':
                        shifts=[ [x-100*num(index[s,k,g,'intact'],a+'_right')/num(index[s,k,g,'intact'],'n') for s,x in zip(seeds,vs)] for a,vs in zip(arms,v)]
                        print('delta',*[f"{mean(d):+.2f} ({sum(x>0 for x in d)}+, {sum(x<0 for x in d)}-)" for d in shifts])
gr=read(Q/'grad.csv')
assert len(gr)==7 and {int(r['seed']) for r in gr}==set(seeds)
print('grad',*[round(mean(float(r[k]) for r in gr),6) for k in gr[0] if k!='seed'])
print('PASS 42 endpoint counts and paired interventions')


srows=read(Q/'settled.csv')
assert len(srows)==168
for sp in ['sparse','depth20']:
    for group in ['all','right','wrong','mixed']:
        rr=[[r for r in srows if r['arm']==a and r['split']==sp and r['group']==group] for a in arms]
        assert all([int(r['seed']) for r in rs]==list(seeds) for rs in rr)
        for rs in rr:
            for r in rs:
                if group=='all':assert int(r['end'])==baseline[sp,int(r['seed']),r['arm']]
                assert int(r['ever'])==int(r['end'])+int(r['relapsed'])
        print(sp,group,sum(int(r['n']) for r in rr[0]))
        if any(int(r['n'])==0 for r in rr[0]):continue
        for key in ['initial','end','always','ever','relapsed']:
            vs=[[100*int(r[key])/int(r['n']) for r in rs] for rs in rr]
            show(key,vs)
            if group=='wrong' and key=='end': print([[round(x,2) for x in v] for v in vs])
