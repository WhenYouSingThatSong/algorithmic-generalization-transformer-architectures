"""Summarize 114 from logged event counts, no model access."""
from pathlib import Path
import csv, hashlib, statistics as st
Q=Path(__file__).resolve().parent
SEEDS=[42,1234,7,2024,2025,2026,7777]
arms=['C','D1','D3']
def rows(name):
    with (Q/name).open() as f:
        return list(csv.DictReader(f))
def save(name,header,lines):
    with (Q/(name+'.csv')).open('x',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(header.split())
        w.writerows(lines)

g=[]
for s in SEEDS:
    r=rows(f'grad-{s}.csv')
    assert [int(x['block']) for x in r]==list(range(32)) and sum(int(x['events']) for x in r)==256
    g.append([s,sum(int(x['hold']) for x in r),sum(int(x['update']) for x in r)]+
             [round(st.mean(float(x[k]) for x in r),9) for k in ['full_delta','removed','masked_delta','cosine']]+
             [sum(float(x['masked_delta'])<float(x['full_delta']) for x in r)])
save('grad','seed hold update full removed masked cosine dropped_blocks',g)
n=[]; p=[]; files=[]
for sp in ['sparse','depth20']:
    for s in SEEDS:
        for tag in ['sites','natural','probe']:
            name=f'{tag}-{s}-{sp}.csv'
            files.append([name,hashlib.sha256((Q/name).read_bytes()).hexdigest()])
        for r in rows(f'natural-{s}-{sp}.csv'):
            assert int(r['seed'])==s and r['split']==sp
            if r['phase']=='H':
                assert int(r['right'])==int(r['prior'])-int(r['first'])-int(r['relapse'])+int(r['recovered'])
            n.append([sp,s]+[r[k] for k in 'arm phase part n right old miss prior first relapse continued recovered perfect'.split()])
        raw=rows(f'probe-{s}-{sp}.csv')
        idx={(r['part'],r['kind'],r['mode'],r['arm']):r for r in raw}
        assert len(idx)==len(raw)
        for k in ['reject1','accept1','acceptMore']:
            for group in ['all','common','recent','stable','other']:
                modes=['intact','self','in']+(['clean','L1A','L1V','L2A','L2V'] if k=='reject1' else [])
                for mode in modes:
                    rr=[idx.get((group,k,mode,a),{}) for a in arms]
                    counts=[int(x.get('n',0)) for x in rr]
                    assert len(set(counts))==1
                    if not counts[0]: continue
                    if group in ['all','common'] or mode in ['intact','self','in'] and k=='reject1':
                        p.append([sp,s,k,group,mode,counts[0]]+[x[f] for x in rr for f in ('right','old','miss','lost','gain')])
save('natural','split seed arm phase part n right old miss prior first relapse continued recovered perfect',n)
for sp in ['sparse','depth20']:
    save('probe_'+sp,'split seed kind part mode n '+' '.join(a+'_'+k for a in arms for k in ['right','old','miss','lost','gain']),
         [x for x in p if x[0]==sp])
save('raw','file sha256',files)
print('PASS',len(g),len(n),len(p),len(files))
