"""Offline audit. Only reads exported results; uses no model code or server."""
from bundle import *
def data(p):return pd.read_csv(root/p)
def unique(a):assert a.is_unique
def equal(a,b):assert np.array_equal(np.asarray(a),np.asarray(b))
def keyed(df,cols):return df.set_index(cols).sort_index()
def tests():
    idx=['task','seed','arm']
    full=keyed(data('natural01/full500.csv').rename(columns={'split':'task'}),idx)
    prior=keyed(data('prior.csv').rename(columns={'split':'task'}),idx)
    assert len(full)==len(prior)==84 and full.sha256.nunique()==28
    pd.testing.assert_frame_equal(full[prior.columns],prior)
    s=keyed(data('natural01/summary.csv'),idx);unique(s.index)
    assert (s.anchor_ok+s.gained-s.lost==s.end).all()
    assert (s.end+s.bothbad+s.lost==s.n).all()
    assert (s.end<=s.n).all()
    assert (s.first_back>=s.first_relapse).all()
    assert (s.first_back<=s.ever_wrong).all()
    p=data('natural01/paired.csv')
    for r in p.itertuples():
        tags=['both_ok','a_only','b_only','both_bad']
        assert sum(getattr(r,i) for i in tags)==r.n
        for l in ('a','b'):
            assert sum(getattr(r,i+'_'+l) for i in tags)==s.loc[(r.task,r.seed,getattr(r,l)),'end']
    d=data('timeline01/directions.csv')
    e=keyed(data('timeline01/ever.csv'),idx)
    for pt,corr in [('reach','reach'),('H','H'),('finalized','fixed')]:
        z=keyed(d[d.point==pt],idx)
        equal(z.wrong+e[corr],s.n)
        equal(z.wrong,z.miss+z.high+z.infeasible_low+z.feasible_ahead+z.ghost)
    rb=data('timeline01/reach_back.csv')
    assert (rb.back==rb.back_same_truth+rb.only_truth_changed+rb.both_changed).all()
    assert (rb.end_right<=rb.back).all()
    equal(rb.groupby(idx).n.sum(),keyed(d[d.point=='reach'],idx).wrong)
    equal(s.anchor_ok,e.fixed);equal(s.end,e.H);equal(s.ever_wrong,e.ever)
    tr=data('timeline01/return.csv')
    equal(s.ever_wrong,tr.groupby(idx).errors.sum())
    equal(s.first_back,tr.groupby(idx).first_back.sum())
    equal(s.back_only_truth_moved,tr.groupby(idx).only_truth_changed.sum())
    g=data('survey01/graphs.csv')
    assert len(g)==1436 and g.selected.sum()==7929
    print('PASS 84 historical references, paired H partition, first reach/error and return')
    for task in sys.argv[1:]:
        records,x=decode(root/'packed',task)
        for r in records['receipts']:
            assert r['model']==full.loc[(task,r['seed'],r['arm']),'sha256']
        org=get(task)
        keys=['task','gid','role','phase']
        assert not org.duplicated(keys).any()
        df=readbundle(task)
        assert df.shape[0]==28*len(org)
        assert ((df.one==df.Y+df.sign)&(df.moves==1)).all()
        assert (df.raw_msg==df.U).all() or len(df[df.ok==0])>0
        q=df[df.ok==1]
        for a in ['raw','same','wrong','edge0','edge1']:
            bad=a in ['wrong','edge1']
            equal(q[a+'_msg'],q.U+q.sign*bad)
            equal(q[a+'_B1'],q.one if bad else q.Y)
            equal(q[a+'_B2'],q.two if bad else q.Z)
        common=df.groupby(['sid','seed']).ok.transform('sum').eq(4)
        strict=common&df.groupby(['sid','seed']).clean.transform('sum').eq(4)
        flags=dict(all=pd.Series(True,index=df.index),own=df.ok==1,common=common,strict=strict)
        folder=root/'reports'
        if not (folder/(task+'-phase.csv')).exists():folder=root/('reports03' if task=='depth20' else 'reports02')
        phase=pd.read_csv(folder/(task+'-phase.csv'));siblings=pd.read_csv(folder/(task+'-siblings.csv'))
        for sample,cond in flags.items():
            main=df[(df.role=='main')&cond]
            sib=df[df.role.str.startswith('sib')&cond].copy()
            sib=sib[sib.groupby(['arm','seed','gid']).sid.transform('size')==2]
            for case in ('raw','same','wrong','edge0','edge1'):
                tab=phase[(phase['sample']==sample)&(phase.case==case)]
                assert (tab.graphs==tab.n).all()
                assert len(main)==tab.n.sum() and tab.true.sum()==(main[case+'_out']==main.Y).sum()
                check=siblings[(siblings['sample']==sample)&(siblings.case==case)]
                assert len(sib)==2*check.n.sum() and check.both.sum()==(sib[case+'_out']==sib.Y).groupby([sib.arm,sib.seed,sib.gid]).all().sum()
        print('PASS',task,len(df),'paired rows; 5 branches; 4 eligibility definitions; sibling alignment')
if __name__=='__main__':tests()
