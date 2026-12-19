"""Group by event and also verify whether historical events reoccur under CPU replay."""
from collect_obs import *
import numpy as np
base=here/'run01';sites=pd.read_csv(here/'sel01/sites.csv')
assert (base/'DONE').exists()
assert len(sites)==8245
folder=here/sys.argv[1];folder.mkdir()
def emit(name,z):
    z.to_csv(folder/(name+'.csv'),index=False,float_format='%.7g')
def read(k,name):
    parts=[]
    for f in sorted(base.glob('*/'+k+'-'+name+'.csv.gz')):
        arm,sd=f.parent.name.split('-')
        d=pd.read_csv(f);d['arm']=arm;parts.append(d)
    return pd.concat(parts,ignore_index=True)
A=[];E=[];B=[];K=[];T=[];L=[]
def sumrow(z,by):
    return z.groupby(by).agg(n=('sid','size'),graphs=('g','nunique'),right=('right','sum'),before=('base','sum'),
       gained=('gain','sum'),lost=('loss','sum'),changed=('changed','sum'),dp=('dp','sum'),new=('new','sum'),fixed=('fixed','sum'),
       edges=('edges','sum'),tfgood=('tfgood','sum'),different=('different','sum'),moved=('moved','sum')).reset_index()
for k in ['test_id','sparse','depth20']:
    print('load',k,flush=True)
    S=sites[sites.task==k]
    b=read(k,'before').merge(S,on='sid',validate='many_to_one')
    t=read(k,'history').merge(S.rename(columns={'t':'ix'}),on='sid',validate='many_to_one')
    z=read(k,'changes')
    for a in ('C','D1','D2','D3'):
        want=S[S.owner.isin([a,'all']+(['pair'] if a in ('D1','D3') else []))]
        assert set(want.sid)==set(z[z.arm==a].sid)
    idx=['sid','arm']
    # Conservative: require original CPU vs historical agreement for target and all direct parents
    # through the event. Confirm both defining models for paired strata.
    t['used']=(t.t<=t.ix+1)&(t.role!='ancestor')
    t['mismatch']=t.bad*t.used
    t['isbad']=(t.fr!=t.truth)
    t['tfbad']=(t.tf!=t.truth)
    t['parbad']=t.isbad&(t.role=='parent')
    t['is_event']=(t.t==t.ix)
    t['jitter']=t.bad*(t.role=='target')*((t.t==t.ix)|(t.t==t.ix+1))
    q=t.groupby(idx).agg(disagree=('mismatch','max'),jitter=('jitter','max')).reset_index()
    q['aligned']=q.groupby('sid').disagree.transform('max')==0
    b=b.merge(q,on=idx,validate='many_to_one')
    B.append(b)
    w=t[(t.section=='s3') & (t.t>=t.initial)&(t.t<=t.ix+1)]
    pvt=w.groupby(idx+['t']).parbad.sum().rename('parbadcount').reset_index()
    u=w[w.role=='target'].merge(pvt,on=idx+['t'])
    u['during']=(u.t==u.ix);u['at_start']=(u.t==u.initial)
    T.append(u[['sid','arm','t','truth','fr','hr','tf','parbadcount','during','at_start']])
    z=z.rename(columns={'fr':'baseval'}).merge(b,on=['sid','arm','pos','where'],validate='many_to_one')
    orig=z[z['mode']=='orig'][idx+['d','p','pred']].rename(columns={'p':'p0','pred':'pred0'})
    z=z.merge(orig,on=idx+['d'],validate='many_to_one')
    assert z.pred0.eq(z.baseval).all()
    assert z[z['mode']=='orig']['new'].sum()==z[z['mode']=='orig'].fixed.sum()==0
    z['right']=(z.pred==z.y);z['base']=(z.pred0==z.y);z['gain']=z.right&~z.base;z['loss']=z.base&~z.right
    z['changed']=z.pred.ne(z.pred0);z['dp']=z.p-z.p0;z['moved']=z.y.ne(z.y0)
    z['tfgood']=z.tf.eq(z.truth);z['different']=z.tf.ne(z.fr)
    z['result']=pd.Series(np.where(z.v0==z.y0,'ok','err'))+pd.Series(np.where(z.base,'_right','_bad'))
    by=['task','section','seed','arm','group','pos','mode','d']
    A.append(sumrow(z,by))
    z=z[z.aligned].copy()
    z['part']=np.where(z.section.eq('s3'),z.group.str.split('_').str[0]+'_'+z.group.str.split('_').str[-1],z.group)
    z['part']=np.where(z.section.eq('s2'),z.group.str.split('_').str[-1],z.part)
    E.append(sumrow(z,['task','section','arm','part','pos','mode','d']))
    z1=z[z.d==1]
    L.append(sumrow(z1,['task','section','seed','arm','part','pos','mode']))
    K.append(sumrow(z1.assign(same_y=~z1.moved,tf_read_ok=z1.tfgood,tf_read_diff=z1.different),['task','section','arm','part','pos','mode','tf_read_ok','tf_read_diff','same_y','result']))
    print(k,len(b),len(z),flush=True)
full=pd.concat(B,ignore_index=True)
assert full.sid.nunique()==len(sites)
emit('keys',full[full.pos==0][['sid','arm','v0','y0','y1','fr1','tf1','upstream_ok','orig_ok','disagree','jitter','aligned']])
emit('eligibility',full.groupby(['task','section','arm','seed','group','pos']).agg(n=('sid','size'),usable=('aligned','sum'),jitter=('jitter','sum'),anydiff=('disagree','sum'),exact_replay=('orig_ok','sum'),dh=('dh','sum'),maxsoft=('maxsoft','sum'),maxexact=('maxexact','sum')).reset_index())
emit('path',pd.concat(T))
emit('aligned',pd.concat(E))
emit('seedwise',pd.concat(L))
emit('by_reference',pd.concat(K))
emit('all',pd.concat(A))
z=full[full.pos==0]
print(z.groupby(['section']).agg(n=('sid','size'),ok=('aligned','sum'),jitter=('jitter','sum')))
for name,files in [('main',['aligned','eligibility','keys','path']),('perseed',['seedwise']),('other',['by_reference','all'])]:
    pack(name,[folder.name+'/'+f+'.csv' for f in files])
