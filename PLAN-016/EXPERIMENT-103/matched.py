"""Check the next-round comparison on the same site, with exactly one
vulnerable node of the requested type. No model execution.
"""
import csv
import json
import sys
from statistics import mean, median
from summarize import root, seeds


def paired():
    for seed in seeds:
        data = {a:json.loads((root/f'{seed}-{a}.json').read_text())['cases'] for a in 'CD'}
        for x,y in zip(*data.values(),strict=True):
            assert all(x[k]==y[k] for k in ('graph','block','t','v','u','phase','delta'))
        for role in ('hold','update'):
            for condition in ('one','all','active','stable'):
                idx=[]
                for i,(x,y) in enumerate(zip(*data.values(),strict=True)):
                    n=x['next']['groups'].get(role,{}).get('n',0)
                    if not (x['pre_ok'] and y['pre_ok'] and n):
                        continue
                    if condition=='one' and n!=1:
                        continue
                    if condition in ('active','stable') and x['phase']!=condition:
                        continue
                    idx.append(i)
                if not idx:
                    continue
                for a in 'CD':
                    items=[data[a][i]['next'] for i in idx]
                    tg=[x['raw']['target'] for x in items]
                    dn=[x['raw'][role] for x in items]
                    clean=sum(x['groups'][role]['errors'][0] for x in items)
                    damaged=sum(x['groups'][role]['errors'][2] for x in items)
                    nb=sum(x['groups'][role]['n'] for x in items)
                    cos=[x['raw']['target_'+role] for x in items if min(x['raw']['target'],x['raw'][role])>1e-8]
                    yield dict(seed=seed,arm=a,role=role,condition=condition,n=len(items),nodes=nb,
                               downstream_wrong=damaged,downstream_clean_wrong=clean,
                               target_wrong=sum(x['groups']['target']['errors'][2] for x in items),
                               downstream_larger=sum(d>t for d,t in zip(dn,tg)),
                               mean_target=mean(tg),mean_downstream=mean(dn),
                               median_target=median(tg),median_downstream=median(dn),
                               cos_n=len(cos),cos_med=median(cos) if cos else None)


if __name__=='__main__':
    rows=list(paired())
    writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k:format(v,'.8g') if isinstance(v,float) else v for k,v in row.items()})
