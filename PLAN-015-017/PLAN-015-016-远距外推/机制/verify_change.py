"""Join interventions to events. Keep both full and history-matched estimates."""
import pandas as pd, numpy as np
from pathlib import Path
f=Path('tables01')
k=pd.read_csv('sel01/sites.csv');b=pd.read_csv(f/'before.csv')
z=pd.read_csv(f/'changes.csv')
r=b.merge(k,on=['sid','seed'],validate='many_to_one')
idx=['sid','arm','seed']
assert len(r)==len(b)
assert set(r.pos).issubset({0,1})
assert len(r[r.pos==0])==2*len(k)
assert (r.groupby('sid').aligned.nunique()==1).all()
assert (r.groupby('sid').arm.nunique()==2).all()
assert (r.task.eq('depth32')==r.arm.isin(['D1','D3'])).all()
u=r[(r.pos==0)&r.aligned].copy()
for a in ['D1','D3']:
    w=u[(u.arm==a)&u.side.isin(['D1','D3'])]
    assert (w.fr1.eq(w.y1)==w.side.eq(a)).all()
for a in ['C','D2']:
    w=u[u.arm==a]
    assert w.v0.eq(w.y0).all()
    assert (w.fr1.ne(w.y1)==w.side.isin([a+'_bad','both_bad'])).all()
    assert w[w.group.str.startswith('clean')].upstream_ok.all()
assert k.sid.is_unique
z=z.merge(r,on=['sid','arm','pos'],validate='many_to_one')
assert len(z)==48924
z['part']=np.where(z.task.eq('depth32'),z.period+'_'+z.side,z.group)
o=z[z['mode']=='orig']
assert o['pred'].eq(o.fr_x).all() and not o['new'].any() and not o.fixed.any()
assert len(o)==len(k)*2*3
z=z.merge(o[idx+['d','pred','p']].rename(columns={'pred':'check','p':'p0'}),on=idx+['d'],validate='many_to_one')
assert (z.check==z.fr_x).all()
z['base']=z.check.eq(z.y);z['right']=z.pred.eq(z.y)
z['gain']=z.right&~z.base;z['loss']=~z.right&z.base
z['dp']=z.p-z.p0
z['same_y']=z.y==z.y0
z['refok']=z.tf1.eq(z.y1)
z['diffsoft']=z.tf.ne(z.truth)
def count(x,keys):
    a=x.groupby(keys).agg(n=('sid','size'),graphs=('g','nunique'),base=('base','sum'),post=('right','sum'),
        gain=('gain','sum'),loss=('loss','sum'),p_diff=('dp','sum'),same_y=('same_y','sum'),refok=('refok','sum'),
        edges=('edges','sum'),new=('new','sum'),fixed=('fixed','sum'),errtf=('diffsoft','sum'),cleaninputs=('upstream_ok','sum')).reset_index()
    assert (a.post-a.base==a.gain-a.loss).all()
    return a
by=['task','part','arm','pos','mode','d']
rows=[];allseed=[]
for tag,x in [('full',z),('aligned',z[z.aligned])]:
    rows.append(count(x,by).assign(coverage=tag))
    allseed.append(count(x,by+['seed','group']).assign(coverage=tag))
pd.concat(rows).to_csv('change_summary.csv',index=False)
pd.concat(allseed).to_csv('change_seed.csv',index=False)
print('events, positions, rows:',len(k),len(b),len(z))
print(u.groupby(['task','part' if 'part' in u else 'group','arm']).size())
