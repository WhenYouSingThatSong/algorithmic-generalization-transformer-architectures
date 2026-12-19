"""Produce small count tables from the archived records. Does not call a model."""
from pathlib import Path
import pandas as pd
import sys
root=Path(__file__).parent
out=root/sys.argv[1];out.mkdir()
tasks=sys.argv[2:]
def read(name):
    return pd.concat([pd.read_csv(root/('reports03' if t=='depth20' else 'reports02')/(t+'-'+name+'.csv')) for t in tasks],ignore_index=True)
def export(name,x):
    x.to_csv(out/(name+'.csv'),index=False)
def table(z,keys,measures):
    for col in ['sign','seed']:
        if col not in keys:continue
        z=pd.concat([z,z.assign(**{col:0})],ignore_index=True)
    return z.groupby(keys,as_index=False)[measures].sum()
j=read('phase');b=read('siblings');d=read('distinct');s=read('source')
k=['task','arm','phase','case']
export('stages',table(j,k+['sample'],['n','true','one','two','keep','other','second','lost','shift_ok']))
export('directions',table(j[j['sample']=='strict'],k+['sign'],['n','true','one','two','keep','other','lost']))
export('strict_advance',table(d[(d.criterion=='legacy')&(d['sample']=='strict')],k+['sign','seed'],['n','true','one','two','keep','other','second']))
export('sibling',table(b,['task','arm','case','sample','tie'],['n','hold','down','both','neither','hold_only','down_only']))
export('sources',table(s[s['sample']=='strict'],['task','arm','phase'],['n','both','neither','node_only','edge_only','controls','tie','fixed_local','global_after']))
export('children',table(b[b['sample']=='strict'],['task','arm','case','seed'],['n','hold','down','both','neither','hold_only','down_only']))
shop=[]
for t in tasks:
    from bundle import readbundle
    a=readbundle(t)
    a['common']=a.groupby(['sid','seed']).ok.transform('min')==1
    a['strict']=a.common&(a.groupby(['sid','seed']).clean.transform('min')==1)
    for role,crit in [('main','all_main'),('main','legacy'),('sibhold','paired')]:
        y=a[(a.role==role)&(a.arm=='C')].copy()
        if crit=='legacy':y=y[y.legacy==1]
        if crit=='paired':
            w=a[(a.role=='sibdown')&(a.arm=='C')][['seed','gid','strict']]
            y=y.merge(w,on=['seed','gid'],suffixes=['','_b']);y=y[y.strict_b]
        y=y[y.strict]
        for ph,g in y.groupby('phase' if role=='main' else 'task'):
            shop.append(dict(task=t,criterion=crit,phase=ph if role=='main' else 'paired',graphs=g.gid.nunique(),sites=g.sid.nunique(),seeds=g.seed.nunique(),n=len(g)))
export('coverage',pd.DataFrame(shop))
