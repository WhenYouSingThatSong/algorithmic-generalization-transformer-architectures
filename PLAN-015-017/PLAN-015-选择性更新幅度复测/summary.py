from pathlib import Path
import csv,hashlib,collections as c,sys,os,json
here=Path(__file__).parent
def read(f):
    with f.open() as file:return list(csv.DictReader(file))
def dump(f,rows):
    with (here/f).open('x',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
arms='C TF-C D1 D2 D3'.split()
seeds=[7,42,1234,2024,2025,2026,7777]
splits=['test_id','sparse','depth20']
def folder(a,s):return here/'runs'/f'{a}-{s}'
pins={(r['arm'],int(r['seed'])):r['sha'] for r in read(here.parent/'plan015-review088-v1/run01/identity.csv')}
assert len(pins)==35
for a in arms:
    for s in seeds:
        assert (folder(a,s)/'done').read_text()=='ok'
        assert read(folder(a,s)/'weight.csv')[0]['sha']==pins[a,s]
def rowint(r):return {k:v if k in ('k','f','kind') else int(v) for k,v in r.items()}
def key(r):
    return (r['gid'],r['t'],r['u'],r['v'],r.get('kind',''),r['delta'],r.get('left',0))
def direction(r,live):
    return r['delta'] if live else r['sign']
def metrics(r,live):
    if live:
        return dict(correct=r['a']==r['goal'],follow=r['a']==r['o'],keep=r['a']==r['old'],two=r['a']==r['z'],second=r['a2']==r['later'],twoTrue=r['z']==r['goal'],oldOne=r['old']==r['o'])
    h,b=r['a']==r['orig'],r['b']==r['change']
    return dict(both=h and b,hold=h,update=b,follow=r['a']==r['b']==r['change'],keep=r['a']==r['b']==r['orig'],second=r['a2']==r['orig'] and r['b2']==r['change'],twoTrue=r['l2']==r['orig'] and r['r2']==r['change'],twoMatch=r['a']==r['l2'] and r['b']==r['r2'])
def reduce(allrows,scope,live):
    agg=c.defaultdict(c.Counter);graphs=c.defaultdict(set)
    for (k,s,a),rr in allrows.items():
        for r in rr:
            d=direction(r,live)
            group=r.get('kind',r['f'])
            idx=(scope,k,s,a,group,d)
            agg[idx].update(metrics(r,live));graphs[idx].add(r['gid'])
            agg[idx]['N']+=1
    for idx,stats in agg.items():
        yield dict(zip(['scope','split','seed','arm','group','delta'],idx),graphs=len(graphs[idx]),**stats)
for mode in ['pair','active']:
    live=mode=='active';out=[];pooled=[];quality=[]
    for k in splits:
        rr=c.defaultdict(list)
        for s in seeds:
            raw=[list(map(rowint,read(folder(a,s)/(k+mode+'.csv')))) for a in arms]
            assert len(set(map(len,raw)))==1
            if live:assert len(raw[0])==len(read(here/'sites2'/(k+'active.csv')))
            else:assert len(raw[0])==2*(len(read(here/'sites2'/(k+'edge.csv')))+len(read(here/'sites2'/(k+'rewire.csv'))))
            assert len({key(r) for r in raw[0]})==len(raw[0])
            for rows in zip(*raw,strict=True):
                assert len({key(r) for r in rows})==1
                for a,r in zip(arms,rows):
                    rr['all',s,a].append(r)
                    if r['ok']:rr['own',s,a].append(r)
                    if all(z['ok'] for z in rows):
                        rr['common',s,a].append(r)
                        if not live and all(z['full'] for z in rows):rr['full',s,a].append(r)
                        if live and all(z['old']!=z['o'] and z['o']!=z['later'] for z in rows):rr['distinct',s,a].append(r)
        for scope,num in ([('match5',5),('match3',3)] if live else [('match4',4),('match3',3),('full4',4)]):
            for s in seeds:
                for a in arms:
                    groups=c.defaultdict(list)
                    for r in rr['full' if scope=='full4' else 'common',s,a]:
                        d=direction(r,live)
                        if abs(d)<=num:
                            groups[r['gid'],r['t'],r['u'],r['v'],r.get('kind',''),d>0].append(r)
                    for v in groups.values():
                        if len(v)==num:
                            assert sorted(abs(direction(r,live)) for r in v)==list(range(1,num+1))
                            rr[scope,s,a].extend(v)
        for (scope,s,a),rows in rr.items():
            if not rows:continue
            out.extend(reduce({(k,s,a):rows},scope,live))
        for scope in sorted({x[0] for x in rr}):
            for a in arms:
                rows=[r for s in seeds for r in rr[scope,s,a]]
                if not rows:continue
                pooled.extend(reduce({(k,0,a):rows},scope,live))
    dump(mode+'_seed.csv',out);dump(mode+'_pool.csv',pooled)
files=[p for root in ('runs','sites2') for p in (here/root).rglob('*') if p.is_file()]+list(here.glob('*.py'))+list(here.glob('*.csv'))
(here/'manifest.json').write_text(json.dumps({str(f.relative_to(here)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=1))
print('verified',len(pins),'models',len(files),'files')
