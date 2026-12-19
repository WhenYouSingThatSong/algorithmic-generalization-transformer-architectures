"""Summaries read local artifacts only. Run in a review copy."""
from pathlib import Path
import pandas as pd,numpy as np
x=pd.read_csv('obs01-review/probe.csv')
s=pd.read_csv('sel01/sites.csv');c=pd.read_csv('sel01/counts.csv')
assert s.sid.nunique()==len(s)==c.chosen.sum()==8245
assert (c.chosen<=c.graphs).all()
assert not s.duplicated(['task','section','owner','seed','group','g']).any()
assert (s.t>=s.initial).all()
assert (s.t<s.end).all()
m=pd.read_csv('obs01-review/model.csv')
assert m.sha.nunique()==len(m)==28
k=['task','arm','seed','label']
m0=x[x.kind=='fields'].set_index(k)
q=x.pivot(index=k,columns='kind',values='ap').join(m0[['fit','test','test_pos','test_gpos']])
q['gain']=q.both-q.fields;q['rate']=q.test_pos/q.test
a=q.reset_index().groupby(['task','arm','label']).agg(denom=('test','sum'),positive=('test_pos','sum'),pos_graphs=('test_gpos','sum'),
    rate=('rate','median'),fields=('fields','median'),h=('h','median'),both=('both','median'),gap=('gain','median'),
    better=('gain',lambda x:(x>0).sum()),valid=('gain','count'))
a.to_csv('probe_summary.csv')
l=pd.read_csv('obs01-review/lens.csv')
assert l.n.sum()==39479160 and l.mismatch.sum()==19260 and (l.lens2==l.n-l.wrong).all()
g=l[l.t>1].groupby(['task','arm','seed','kind'])[['n','delta','cos']].sum()
g['mean_delta']=g.delta/g.n;g['mean_cos']=g.cos/g.n
g.to_csv('motion.csv')
mm=Path('miss01-review/probe.csv')
if mm.exists():
    w=pd.read_csv(mm)
    assert len(w)==756
    u=w.groupby(['task','arm','kind','subset'])[['n','ng','hit','sae','base_sae','closer']].sum(min_count=1)
    u['mae']=u.sae/u.n;u['base_mae']=u.base_sae/u.n;u['accuracy']=u.hit/u.n
    u.to_csv('distance_errors.csv')
print('validated selection, observation and model keys')
