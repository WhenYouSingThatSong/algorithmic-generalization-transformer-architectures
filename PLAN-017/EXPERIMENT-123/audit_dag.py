"""Summarise archived 123 traces. No model or GPU imports."""
import collections, csv, gzip, hashlib, json
from pathlib import Path
import delayed_use as du
import equal_values as eq

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'output'
META=json.loads((OUT/'run.json').read_text())


def total(rows):
    return {k:sum(r[k] for r in rows) for k in rows[0]}


def checked_flags(seq):
    assert seq
    drop=seq[0] and not all(seq)
    back=drop and any(seq[seq.index(False)+1:])
    relapse=back and not all(seq[seq.index(True,seq.index(False)+1):])
    return drop,back,relapse


def assess(r,trio):
    T,w=r['T'],r['wait']
    s=T-1-w  # 1-based reference availability
    u,z=126,127
    y,v=r['truth'],r['value']
    ids,var=r['ids'],r['variable']
    long=next(i for i in r['parents'][z] if i!=u)
    assert s==r['depth'][u]+1 and len(v)==len(var)==T
    assert r['depth'][long]+1==T-1 and y[z]==(y[long]+y[u])%23
    assert all(len(row)==128 and all(0<=x<=24 for x in row) for row in v)
    assert r['patch']['self']==v[-1][z]
    ans=v[-1][z]
    ok=ans==y[z]
    parent,leaf=r['parents'][u]
    if parent==1:parent,leaf=leaf,parent
    assert leaf==1
    inputs=v[s-2]
    start=v[s-1][u]
    now=v[-2][u]
    end_long=v[-2][long]
    waiting=[row[u]==y[u] for row in v[s-1:-1]]
    assert len(waiting)==w+1
    drop,back,relapse=checked_flags(waiting)
    early=r['patch']['early']==y[z]
    names=var[s-2][parent]==ids[parent] and var[s-2][leaf]==ids[leaf]
    good=inputs[parent]==y[parent] and inputs[leaf]==y[leaf]
    running=waiting[0] and not waiting[-1]
    valid=now<23 and end_long<23
    both=waiting[-1] and end_long==y[long]
    other={t['truth'][u] for t in trio if t['wait']!=w}-{y[u]}
    stats=dict(n=1,pre=any(row[u]==y[u] for row in v[:s-1]),start=waiting[0],
               ever_lost=drop,back=back,relapse=relapse,lost=running,
               late=not waiting[0] and waiting[-1],use=waiting[-1],long_ok=end_long==y[long],
               z=ok,z_prev=v[-2][z]==y[z],nodes=sum(a==b for a,b in zip(y,v[-1])),
               all_nodes=v[-1]==y,never=not any(waiting),other_ready=both,
               start_bad_good_parents=good and not waiting[0],parents_ok=good,
               good_named=good and names,bad_good_named=good and names and not waiting[0],
               ref_alt_possible=bool(other),ref_alt_match=start in other,
               bad_start_empty=start>=23,bad_use_empty=now>=23,
               bad_z_both_good=not ok and both,
               bad_z_u_only=not ok and not waiting[-1] and end_long==y[long],
               bad_z_long_only=not ok and waiting[-1] and end_long!=y[long],
               bad_z_both_wrong=not ok and not waiting[-1] and end_long!=y[long],
               bad_z_lost=not ok and running,bad_z_lost_long_ok=not ok and running and end_long==y[long],
               bad_z_named_good=not ok and both and var[-2][u]==ids[u] and var[-2][long]==ids[long],
               bad_z_sum=not ok and valid and ans==(now+end_long)%23,
               bad_z_valid=not ok and valid,early_z=early,fix=not ok and early,break_z=ok and not early,
               fix_lost=not ok and early and running,fix_lost_long_ok=not ok and early and running and end_long==y[long],
               break_stable=ok and all(waiting) and not early,
               stable_z=ok and all(waiting),ok_with_u_wrong=ok and not waiting[-1])
    assert stats['start']-stats['lost']+stats['late']==stats['use']
    assert stats['ever_lost']==stats['lost']+int(stats['back'] and waiting[-1])
    assert sum(stats[k] for k in ['bad_z_both_good','bad_z_u_only','bad_z_long_only','bad_z_both_wrong'])==1-ok
    if w==0:assert early==ok and not drop
    j=next(k for k,t in enumerate(trio) if t['wait']==w)
    for name,shift in [('next',1),('prev',-1)]:
        donor=trio[(j+shift)%3]
        dy=donor['truth'][u]
        assert donor['truth'][long]==y[long] and donor['ids']==ids
        eligible=both and ok and donor['value'][-2][u]==dy
        target=(dy+y[long])%23
        assert target==donor['truth'][z]
        changed=r['patch'][name]
        diff=dy!=y[u]
        for key,event in dict(same=eligible and not diff,
                              same_lost=eligible and not diff and changed!=y[z],
                              diff=eligible and diff,follow=eligible and diff and changed==target,
                              stay=eligible and diff and changed==y[z]).items():
            stats[key]=stats.get(key,0)+int(event)
    return stats


def dump(file,table):
    with (OUT/file).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(table)


def compare(a,b):
    return dict(pairs=1,win=b['z'] and not a['z'],loss=a['z'] and not b['z'],
                s_pair=a['start'] and b['start'],
                s_win=a['start'] and b['start'] and b['z'] and not a['z'],
                s_loss=a['start'] and b['start'] and a['z'] and not b['z'],
                du_win=b['use'] and not a['use'],du_loss=a['use'] and not b['use'],
                drop_win=a['lost'] and not b['lost'],drop_loss=b['lost'] and not a['lost'])


def main():
    rows={}
    assert len(META['traces'])==4
    for arm,h in META['traces'].items():
        path=OUT/(arm+'.jsonl.gz')
        with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h
        with gzip.open(path,'rt') as f:
            for line in f:
                r=json.loads(line)
                assert r['arm']==arm
                key=arm,r['version'],r['T'],r['gid'],r['wait']
                assert key not in rows
                rows[key]=r
    assert len(rows)==6144
    prefix_checks=prefix_mismatch=0
    summary=[]
    pairs=[]
    cases=[]
    for version in ('base','equal'):
        for d in du.DEPTHS:
            T=d+2
            scores={}
            for gid in range(64):
                gs=du.family(d,gid) if version=='base' else eq.matched(d,gid)[0]
                for arm in META['traces']:
                    trio=[rows[arm,version,T,gid,w] for w in sorted(gs)]
                    # The 126 definitions before u are unchanged. Report, don't filter.
                    for sibling in trio[1:]:
                        prefix_checks+=1
                        prefix_mismatch+=int(any(a[:126]!=b[:126] for field in ('value','variable')
                            for a,b in zip(sibling[field],trio[0][field],strict=True)))
                    for r in trio:
                        w=r['wait']
                        for field in ('truth','parents','depth'):
                            assert r[field]==[a[field] for a in gs[w]['nodes']]
                        scores[arm,w,gid]=assess(r,trio)
                        cases.append(dict(arm=arm,version=version,T=T,wait=w,gid=gid,**scores[arm,w,gid]))
            for arm in META['traces']:
                for w in sorted(gs):
                    block=[scores[arm,w,i] for i in range(64)]
                    summary.append(dict(arm=arm,version=version,T=T,wait=w,**total(block)))
                    controls=[(arm,0)] if w else []
                    if arm=='hold':controls.append(('initial',w))
                    if arm in ('semantic','noise'):controls.append(('hold',w))
                    for a,j in controls:
                        diff=total([compare(scores[a,j,i],b) for i,b in enumerate(block)])
                        pairs.append(dict(version=version,T=T,arm=arm,wait=w,ref=a,ref_wait=j,**diff))
    assert len(summary)==96 and len(pairs)==136
    dump('counts.csv',summary)
    dump('pairs.csv',pairs)
    dump('case_stats.csv',cases)
    dump('prefix.csv',[dict(contrasts=prefix_checks,different=prefix_mismatch)])
    files=['prefix.csv','counts.csv','pairs.csv','case_stats.csv','run.json','../audit_dag.py']
    dump('audit.csv',[dict(file=f,sha256=hashlib.sha256((OUT/f).read_bytes()).hexdigest()) for f in files])
    print('PASS',len(cases),len(summary),len(pairs))


if __name__=='__main__':
    main()
