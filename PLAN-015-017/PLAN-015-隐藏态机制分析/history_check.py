from collect_obs import *
import numpy as np
q=pd.read_csv(here/'sel01/D13_all.csv.gz')
s=pd.read_csv(here/'sel01/sites.csv')
path=here.parent/'plan015-expanded088-v1'/'natural01'
rows=[]
for sd,r in q.groupby('seed'):
    with np.load(path/f'depth20-{sd}.npz') as z:
        n=np.arange(len(r))
        k=pd.MultiIndex.from_arrays([z['gid'],z['v']]).get_indexer(pd.MultiIndex.from_frame(r[['g','v']]))
        assert (k>=0).all()
        y=z['reference'][1:,k];a=z['D1'][:,k];b=z['D3'][:,k]
        start=r.start.to_numpy();end=r.end.to_numpy();t=r.t.to_numpy()
        assert (a[start-1,n]==r.D1start).all() and (b[start-1,n]==r.D3start).all()
        A=a==y;B=b==y
        assert not (A[start-1,n]|B[start-1,n]).any()
        rounds=np.arange(1,21)[:,None]
        valid=(rounds>=start)&(rounds<=end)
        diff=(A^B)&valid
        first=np.where(diff.any(0),diff.argmax(0)+1,0)
        assert (np.where(first>0,first-1,np.where(end>start,end-1,-1))==t).all()
        r=r.copy()
        r['both_before']=((A&B)&valid&((first==0)|(rounds<first))).any(0).astype(int)
        r['D1_end_ok']=A[end-1,n].astype(int)
        r['D3_end_ok']=B[end-1,n].astype(int)
        rows.append(r)
w=pd.concat(rows)
g=w.groupby(['seed','group','both_before']).agg(n=('g','size'),graphs=('g','nunique'),D1_end=('D1_end_ok','sum'),D3_end=('D3_end_ok','sum')).reset_index()
z=s[s.section=='s3'].merge(w,on=['seed','g','v','group','t'],validate='one_to_one')
assert len(z)==1298
g.to_csv(here/'sel01/joint.csv',index=False)
z[['sid','both_before','D1_end_ok','D3_end_ok']].to_csv(here/'sel01/joint_sites.csv',index=False)
print(g.groupby(['group','both_before']).n.sum().unstack(fill_value=0))
pack('joint',['sel01/joint.csv','sel01/joint_sites.csv'])
