"""Run after decoding summaries. No model imports."""
import pandas as pd,numpy as np,sys
from pathlib import Path
folder=Path(sys.argv[1])
def get(n):return pd.read_csv(folder/(n+'.csv'))
s=pd.read_csv('sel01/sites.csv')
b=get('keys').merge(s,on='sid',validate='many_to_one')
assert b.sid.nunique()==len(s)==8245
assert len(b)==len(s)+sum(s.section=='s3')+3*sum(s.section=='s4')
assert not b.duplicated(['sid','arm']).any()
assert b.groupby('sid').aligned.nunique().max()==1
print('alignment',b.groupby('section').agg(n=('sid','size'),aligned=('aligned','sum'),jitter=('jitter','sum')))
v=b[b.aligned].copy();v['ok']=(v.fr1==v.y1)
r=v[v.section=='s4']
for a in ['C','D2']:
    w=r[r.arm==a]
    assert (w.v0==w.y0).all()
    assert (w.ok==~(w.group.str.endswith(a+'_bad')|w.group.str.endswith('both_bad'))).all()
    assert w[w.group.str.startswith('clean')].upstream_ok.all()
for a in ['D1','D3']:
    w=v[(v.section=='s3')&(v.arm==a)&~v.group.str.endswith('no_split')]
    assert (w.ok==w.group.str.endswith(a)).all()
m=v[v.section=='s2']
print('4.2',m.groupby(['task','arm']).agg(n=('sid','size'),already_ok=('ok','sum')))
assert (m.group.str.endswith('wrong')==m.v0.ne(m.y0)).all()
z=get('aligned')
assert not z.isna().any().any()
assert ((z.right-z.before)==(z.gained-z.lost)).all()
assert (z.gained+z.lost<=z.changed).all()
o=z[z['mode']=='orig'];assert (o.changed==0).all() and (o.dp==0).all()
assert (o.groupby('d').n.sum()==len(v)).all()
A=get('seedwise')
cols=['task','section','arm','part','pos','mode'];num=['n','right','before','gained','lost','changed','new','fixed','edges']
one=z[z.d==1].groupby(cols)[num].sum()
pd.testing.assert_frame_equal(A.groupby(cols)[num].sum(),one)
if (folder/'all.csv').exists():
    a=get('all')
    assert (a[a['mode']=='orig'].groupby('d').n.sum()==len(b)).all()
    pd.testing.assert_frame_equal(get('by_reference').groupby(cols)[num].sum(),one)
joint=pd.read_csv('sel01/joint.csv')
q=joint[~joint.group.str.endswith('neither')].groupby(['group','seed']).n.sum()
c=pd.read_csv('sel01/counts.csv')
pd.testing.assert_series_equal(q,c[c.section=='s3'].groupby(['group','seed']).events.sum(),check_names=False)
print('verified keys, selection, strata, outcomes and denominators')
