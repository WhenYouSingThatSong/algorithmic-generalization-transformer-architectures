"""Check graph-level transfer, support and arm intersection before reading outcomes."""
from pathlib import Path
import pandas as pd,numpy as np,sys,json
folder=Path('tables01')
def get(name):return pd.read_csv(folder/(name+'.csv'))
s=pd.read_csv('pre01/pool.csv');R=pd.read_csv('sel01/sites.csv');C=pd.read_csv('sel01/counts.csv')
assert len(s)==192 and s.g.nunique()==192 and s.peak.max()<144
assert len(R)==R.sid.nunique()==C.picked.sum()
assert not R.duplicated(['task','seed','g','group']).any()
assert R.groupby(['task','seed','group']).size().max()<=4
assert R.g.isin(s[s.task.isin(['sparse128','depth32'])].g).all()
w=get('weights')
prior=pd.read_csv('../../PLAN-015-隐藏态机制分析/obs01-review/model.csv')
assert len(w.merge(prior,on=['arm','seed','sha'],validate='one_to_one'))==28
ap=get('ap')
keys=['src','test','label','sub','arm','seed','fold']
assert not ap.duplicated(keys+['kind']).any()
assert (ap.src.eq(ap.test)==(ap.fold>=0)).all()
for col in ['n','pos','graphs','posgraphs','train','posfit','gfit','pgfit']:
    assert ap.groupby(keys)[col].nunique().max()==1
empty=(ap.pos==0)|(ap.pos==ap.n)|(ap.posfit==0)|(ap.posfit==ap.train)
assert ap.ap.isna().eq(empty).all()
base=ap[ap.kind=='fields'].set_index(keys).drop(columns=['kind','auc']).rename(columns={'ap':'fields'})
t=base.join(ap[ap.kind=='both'].set_index(keys).ap.rename('both'))
t['diff']=t.both-t.fields;t=t.reset_index()
t.to_csv('ap_detail.csv',index=False)
K=['src','test','label','sub','arm','seed']
p=t.groupby(K).agg(n=('n','sum'),pos=('pos','sum'),graphs=('graphs','sum'),posgraphs=('posgraphs','sum'),
                    fields=('fields','mean'),both=('both','mean'),diff=('diff','mean'),validfold=('diff','count')).reset_index()
p['rate']=p.pos/p.n
p.loc[p.validfold!=np.where(p.src==p.test,4,1),['fields','both','diff']]=np.nan
p.to_csv('ap_per_seed.csv',index=False)
a=p.groupby(K[:-1]).agg(n=('n','sum'),pos=('pos','sum'),posgraphs=('posgraphs','sum'),baseline=('rate','median'),
            fields=('fields','median'),both=('both','median'),change=('diff','median'),up=('diff',lambda u:(u>0).sum()),valid=('diff','count'))
a.to_csv('ap_overview.csv')
print(s.groupby('task').agg(n=('g','size'),Hmin=('H','min'),Hmax=('H','max'),peak=('peak','max'),novel=('novel','sum')))
u=get('pair')
pn=['task','seed','gid','left']
assert len(u)==s.paired.sum()*56 and not u.duplicated(pn+['arm']).any()
assert (u.groupby(pn).arm.nunique()==4).all() and u.groupby(pn)[['old','new','u','v','t']].nunique().eq(1).all().all()
u['sign']=u.new-u.old;assert (u.sign.abs()==1).all()
u['own']=u.eligible.eq(1)&u.normal.eq(u.old)&u.normal2.eq(u.new)
u['common']=u.groupby(pn).own.transform('all')
u['normal_ok']=u.normal.eq(u.old)&u.normal2.eq(u.new)
for suffix in ['','2']:
    s1=u['hold'+suffix];s2=u['fix'+suffix]
    u['correct'+suffix]=s1.eq(u.old)&s2.eq(u.new)
    u['follow'+suffix]=s1.eq(u.new)&s2.eq(u.new)
    u['retain'+suffix]=s1.eq(u.old)&s2.eq(u.old)
    u['reverse'+suffix]=s1.eq(u.new)&s2.eq(u.old)
    u['other'+suffix]=~u[['correct'+suffix,'follow'+suffix,'retain'+suffix,'reverse'+suffix]].any(axis=1)
u.to_csv('paired_detail.csv',index=False)
counts=['normal_ok','correct','follow','retain','reverse','other','correct2','follow2','retain2','reverse2','other2']
rows=[]
for split,m in [('all',u),('local',u[u.eligible==1]),('own',u[u.own]),('common',u[u.common])]:
    for i,g in m.groupby(['task','arm','seed','sign']):
        rows.append(dict(zip(['task','arm','seed','sign'],i),sample=split,n=len(g),**g[counts].sum().to_dict()))
pd.DataFrame(rows).to_csv('paired_summary.csv',index=False)
print(u.groupby(['task','arm'])[['eligible','own','common']].sum(),len(u))
