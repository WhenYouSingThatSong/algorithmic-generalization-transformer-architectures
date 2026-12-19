"""Reconstruct lossless paired observations. Directory must be new. Counts are integers."""
from bundle import *
def tally(df,group,flags):
    z=df[group+['gid']].assign(**{k:(v.astype('int64') if hasattr(v,'astype') else v) for k,v in flags.items()})
    return z.groupby(group,as_index=False).agg(n=('gid','size'),graphs=('gid','nunique'),**{k:(k,'sum') for k in flags})
def summarize(t):
    df=readbundle(t).rename(columns={'local_x':'local','local_y':'local_t'})
    assert (df['ok']==df.local*df.supply).all() and (df.clean==(df.raw_out==df.Y)).all()
    cols=['sid','seed']
    df['common']=df.groupby(cols).ok.transform('min').eq(1)
    df['strict']=df.common&df.groupby(cols).clean.transform('min').eq(1)
    a=df[df.role=='main'].copy()
    assert not a.duplicated(['arm','seed','phase','gid']).any()
    sib=df[df.role=='sibhold'].merge(df[df.role=='sibdown'],on=['task','arm','seed','gid','t','u','sign','same','wrong','ia','da','ib','db','U'],suffixes=('_a','_b'),validate='one_to_one')
    assert len(sib)*2+len(a)==len(df)
    assert ((sib.nopt_a>=2)&(sib.recent_u_a==1)&(sib.sign==-1)&(sib.O_a==sib.Y_a)&(sib.O_b>sib.Y_b)).all()
    # Check the exact same parent state intervention was used in both child measurements.
    for z in ('raw','same','wrong','edge0','edge1'):
        for k in ('msg','parent'):assert (sib[z+'_'+k+'_a']==sib[z+'_'+k+'_b']).all()
    parts={k:[] for k in ('phase','distinct','siblings','source','unmerged','site_coverage')}
    for sample in ['all','own','common','strict']:
        if sample=='all':
            m=a.copy();s=sib.copy()
        else:
            key='ok' if sample=='own' else sample
            m=a[a[key].eq(1)].copy()
            s=sib[sib[key+'_a'].eq(1)&sib[key+'_b'].eq(1)].copy()
        m['sample']=s['sample']=sample
        group=['task','arm','seed','sample','phase','sign']
        w=m.wrong_out==m.Y;e=m.edge1_out==m.Y
        parts['source'].append(tally(m,group,dict(both=w&e,neither=~w&~e,node_only=w&~e,edge_only=e&~w,
          controls=(m.same_out==m.Y)&(m.edge0_out==m.Y),same_codes=(m.wrong_msg==m.edge1_msg),already=m.prior==m.Y,
          fixed_local=m.t>=m.local_t,global_after=m.t>=m.H,tie=m.nopt>1)))
        parts['site_coverage'].append(tally(m,group,dict(distinct=m.distinct,legacy=m.legacy,sham=m.clean,unambiguous=(m.O!=m.Y)&(m.Y!=m.two),moved=m.moves)))
        for case in ('raw','same','wrong','edge0','edge1'):
            b1=m[case+'_B1'];b2=m[case+'_B2'];pred=m[case+'_out'];true=pred==m.Y;next_ok=m[case+'_second']==m.Z
            flags=dict(true=true,one=pred==b1,two=pred==b2,keep=pred==m.prior,other=~(true|(pred==b1)|(pred==b2)|(pred==m.prior)),
               second=next_ok,both=true&next_ok,lost=(m.clean==1)&~true,parent=m[case+'_parent']==m.U_next,
               shift_ok=(m[case+'_msg']==m.U+(m.sign if case in ('wrong','edge1') else 0)),
               diff12=b1!=b2,only1=(pred==b1)&(b1!=b2),only2=(pred==b2)&(b1!=b2),
               diffY1=m.Y!=b1,winY1=true&(m.Y!=b1),diffY2=m.Y!=b2,winY2=true&(m.Y!=b2),
               diffYO=m.Y!=m.prior,winYO=true&(m.Y!=m.prior))
            parts['phase'].append(tally(m,group,flags).assign(case=case))
            if case in ('wrong','edge1'):
                for kind in ['distinct','legacy']:
                    vv=m[kind].eq(1)
                    if sample!='all':
                        assert ((b1[vv]==m.one[vv])&(b2[vv]==m.two[vv])&(m.prior[vv]==m.O[vv])).all()
                    parts['distinct'].append(tally(m[vv],group,{k:v[vv] for k,v in flags.items()}).assign(case=case,criterion=kind))
                if sample in ('common','strict'):
                    # Additional descriptive breakdown for overlap and timing, no post-response filtering.
                    b=m.assign(tied=m.nopt.gt(1).astype(int),local_done=m.t.ge(m.local_t).astype(int),
                               whole_done=m.t.ge(m.H).astype(int))
                    for col in ['recent_u','recent_v','tied','local_done','whole_done']:
                        parts['unmerged'].append(tally(b.rename(columns={col:'value'}),group+['value'],
                            dict(true=true,one=pred==b1,two=pred==b2)).assign(case=case,key=col))
            ha=s[case+'_out_a']==s.Y_a;hb=s[case+'_out_b']==s.Y_b
            parts['siblings'].append(tally(s.assign(tie=s.nopt_b.gt(1).astype(int)),['task','arm','seed','sample','sign','tie'],
                dict(hold=ha,down=hb,both=ha&hb,neither=~ha&~hb,hold_only=ha&~hb,down_only=~ha&hb,
                  follow_both=(s[case+'_out_a']==s[case+'_B1_a'])&(s[case+'_out_b']==s[case+'_B1_b']))).assign(case=case))
    for k,v in parts.items():
        z=pd.concat(v,ignore_index=True)
        if k=='distinct':
            j=z[z['sample']!='all']
            assert (j.n==j.true+j.one+j.two+j.keep+j.other).all()
        if k=='source':assert (z.n==z.both+z.neither+z.node_only+z.edge_only).all()
        if k=='siblings':assert (z.n==z.both+z.neither+z.hold_only+z.down_only).all()
        z.to_csv(out/(t+'-'+k+'.csv'),index=False)
    print('verified',t,len(a),len(sib),len(df))
if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir()
    for t in sys.argv[2:]:summarize(t)
