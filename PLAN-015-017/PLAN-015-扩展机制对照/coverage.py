"""Post-hoc audit of round coverage. Output is descriptive, not an added selection rule."""
from bundle import *
rows=[]
for task in ['test_id','sparse','depth20']:
    a=readbundle(task)
    a['common']=a.groupby(['sid','seed']).ok.transform('min')
    a['strict']=a.common*a.groupby(['sid','seed']).clean.transform('min')
    a['ok_clean']=a.ok*a.clean
    a['one_eq_two']=(a.one==a.two).astype(int)
    a['two_eq_old']=(a.two==a.O).astype(int)
    a['two_eq_truth']=(a.two==a.Y).astype(int)
    a['main']=a.role.eq('main')
    for tag,r in [('legacy',a[a.main&a.legacy.eq(1)]),('allmain',a[a.main]),('brother',a[~a.main])]:
        for lab,df in [('all',r),('own',r[r.ok==1]),('common',r[r.common==1]),('strict',r[r.strict==1])]:
            x=df.groupby(['task','arm','phase','role','t']).agg(n=('gid','size'),graphs=('gid','nunique'),local_ok=('local_x','sum'),supply=('supply','sum'),clean=('clean','sum'),one_eq_two=('one_eq_two','sum'),two_eq_old=('two_eq_old','sum'),two_eq_truth=('two_eq_truth','sum')).reset_index()
            rows.append(x.assign(scope=tag,sample=lab))
z=pd.concat(rows,ignore_index=True)
z.to_csv(root/'overview/round_coverage.csv',index=False)
print(z[(z.task=='depth20')&(z.arm=='C')&(z.scope=='legacy')].pivot(index='t',columns='sample',values='n').fillna(0).astype(int))
print(z[(z.task=='depth20')&(z.arm=='C')&(z.scope=='allmain')&(z['sample']=='strict')].groupby('phase')[['n','one_eq_two','two_eq_old','two_eq_truth']].sum())
