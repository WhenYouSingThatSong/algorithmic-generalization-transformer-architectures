"""Summarize matched event and batch gradients, Python standard library only.
Run alongside the 14 JSON outputs. Print one CSV to stdout per argument.
"""
import csv
import json
import hashlib
import sys
import math
from pathlib import Path
from statistics import mean, median
from collections import Counter

root=Path(__file__).resolve().parent
seeds=(42,1234,7,2024,2025,2026,7777)
names=('target','hold','update','other')
pairs=('target_hold','target_update','hold_update')
reference=None


def avg(v):
    return mean(v) if v else None


def med(v):
    return median(v) if v else None


def summarize(data):
    seed,arm,events,batches=[data[k] for k in ('seed','arm','cases','batches')]
    assert len(events)==256 and len(batches)==32
    for w in ['next','all']:
        cs=[e[w] for e in events]
        bs=[e[w] for e in batches]
        base=dict(seed=seed,arm=arm,window=w)
        for k in (*names,'total'):
            inc=[x for x in cs if k=='total' or k in x['groups']]
            g=[g for x in cs for name,g in x['groups'].items() if k in (name,'total')]
            n=sum(r['n'] for r in g)
            loss=[sum(r['loss'][i] for r in g) for i in range(3)]
            err=[sum(r['errors'][i] for r in g) for i in range(3)]
            assert err[0]==err[1]
            vals=[x['raw'][k] for x in inc]
            bm=[x['raw'].get(k,0.) for x in bs]
            row=dict(**base,group=k,events=len(inc),nodes=n,err_clean=err[0],err_inj=err[2],
                     loss=sum(loss)/32,dist=loss[0]/32,reach=loss[1]/32,parent=loss[2]/32,
                     mean_norm=sum(vals)/256,per_node=sum(vals)/n,median_present=med(vals),
                     top5=sum(sorted(vals)[-5:])/sum(vals) if sum(vals) else None,
                     batch_mean=avg(bm),batch_median=med(bm),
                     cut_mean=mean(x['cut'].get(k,0.) for x in cs),
                     value_mean=mean(x['value'].get(k,0.) for x in cs),
                     cut_batch=mean(x['cut'].get(k,0.) for x in bs),
                     value_batch=mean(x['value'].get(k,0.) for x in bs))
            yield "groups",row
        for unit,xs in (('site',cs),('batch',bs)):
            for pair in pairs:
                a,b=pair.split('_')
                inc=[x for x in xs if a in x['raw'] and b in x['raw']]
                row=dict(**base,unit=unit,pair=pair,n=len(inc))
                for mode in ['raw','value']:
                    run=[x[mode] for x in inc]
                    c=[g[pair] for g in run if min(g[a],g[b])>1e-8]
                    stable=[g[pair] for g in run if min(g[a],g[b])>1e-5]
                    assert all(abs(t)<1.001 for t in c)
                    for field,val in dict(n=len(c),mean=avg(c),median=med(c),negative=avg([int(t<0) for t in c]),
                            above_n=len(stable),above_mean=avg(stable),above_median=med(stable),
                            second_larger=avg([int(g[b]>g[a]) for g in run])).items():
                        row[mode+"_"+field]=val
                yield "direction",row
        for label,inc in [(s,[x[w] for x in events if x['phase']==s]) for s in ('active','stable')]+[
                (str(d),[x[w] for x in events if x['delta']==d]) for d in (-5,-2,-1,1,2,5)]:
            row=dict(**base,stratum=label,sites=len(inc))
            for a in (*names,'total'):
                row[a]=avg([x['raw'].get(a,0.) for x in inc])
                row[a+'_n']=sum(x['groups'][a]['n'] for x in inc if a in x['groups']) if a!='total' else sum(r['n'] for x in inc for r in x['groups'].values())
            yield 'strata',row


def emit(name):
    global reference
    rows=[]
    for seed in seeds:
        for arm in 'CD':
            p=root/f'{seed}-{arm}.json'
            content=p.read_bytes()
            obj=json.loads(content)
            assert (obj['seed'],obj['arm'])==(seed,arm)
            events=obj['cases']
            const=[{k:v for k,v in x.items() if k not in ('pre_ok','next','all','separate')} for x in events]
            if reference is None:
                reference=const
            assert reference==const
            assert len({e['graph'] for e in const})==256
            for x in events:
                assert x['next']['groups']['target']['n']==1
                assert x['all']['groups']['target']['n']==x['T']-x['t']
                assert all(x[w]['groups'][g]['errors'][0]==x[w]['groups'][g]['errors'][1]
                           for w in ['next','all'] for g in x[w]['groups'])
            if name=='manifest':
                rows.append(dict(seed=seed,arm=arm,sha256=obj['sha'],data_sha256=hashlib.sha256(content).hexdigest(),
                                 pre_ok=sum(r['pre_ok'] for r in events),separate=sum('separate' in r for r in events)))
            elif name!='sites':
                rows.extend(row for table,row in summarize(obj) if table==name)
    if name=='sites':
        rows=reference
    writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    for r in rows:
        writer.writerow({k:format(v,'.8g') if isinstance(v,float) else v for k,v in r.items()})


if __name__=='__main__':
    emit(sys.argv[1])
