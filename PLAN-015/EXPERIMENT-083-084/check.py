"""Run locally from this directory. Summary tables stay local, large row-level files are on the server."""
import csv, hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
def read(k):
    with (root/(k+'.csv')).open(encoding='utf-8') as f:return list(csv.DictReader(f))
def check():
    for line in (root/'scripts.sha256').read_text().splitlines():
        h,f=line.split()
        assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h,f
    n=0
    for d in ['graph','seq','prefix','held']:
        for line in (root/d/'checksums.txt').read_text().splitlines():
            name,count,digest=line.split()
            f=root/d/name
            if not f.exists() and name in ('events.csv','pairs.csv'):continue
            assert hashlib.sha256(f.read_bytes()).hexdigest()==digest,f
            assert len(read(d+'/'+f.stem))==int(count)
            n+=1
    ep=read('graph/episodes')
    assert len(ep)==128 and sum(int(r['N']) for r in ep)==4205
    for r in ep:
        assert int(r['eligible'])<=int(r['N']) and int(r['hidden_true'])+int(r['hidden_wrong'])<=int(r['eligible'])
        if r['kind'] in ['stay3','relapse3']:assert r['N']==r['any_return']
    for r in read('graph/advance'):
        assert int(r['N'])-int(r['hit'])>=int(r['next_match'])>=int(r['read_unchanged'])
    src=read('graph/sources')+read('seq/sources')
    assert len({r['model'] for r in src})==18
    prev={r['path']:r for p in ['seq','graph'] for r in read('../EXPERIMENT-082/tables/'+p+'_sources')}
    for r in src:
        if r['file'] in prev:
            row=prev[r['file']]
            assert (row['identity'],row['sha'])==(r['model'],r['digest'])
        else:assert 'plan015-c-083/' in r['file']
    transfer=read('seq/transfer')
    assert len(transfer)==1440 and sum(int(r['calibrated']) for r in transfer)==288
    assert all(int(r['N'])==768 for r in transfer)
    pairs=read('seq/swap')
    assert len(pairs)==270
    for r in pairs:
        assert int(r['replay_mismatch'])==0
        assert 0<=int(r['both_steps'])<=int(r['follow'])<=int(r['N'])<=int(r['eligible'])
        if r['mode']=='transfer':assert sum(int(r[k]) for k in ('receiver','donor_next','follow'))<=int(r['N'])
        if r['mode']=='equal':assert r['follow']==r['receiver']
        if r['mode']=='shared_op':assert r['follow']==r['donor_next']
    for r in pairs:
        if r['subset']=='overlap' and r['mode']=='equal':
            q=next(z for z in pairs if z['mode']=='transfer' and all(z[k]==r[k] for k in ('task','seed','r','n','subset')))
            assert r['N']==q['N']
    pre=read('prefix/prefix')
    assert len(pre)==360
    for r in pre:
        assert 0<=int(r['both'])<=int(r['donor'])<=int(r['N'])
        assert int(r['donor'])+int(r['original'])<=int(r['N'])
        if r['subset']=='paired':
            assert int(r['imitate'])==int(r['donor']) and int(r['changed'])+int(r['original'])==int(r['N'])
            q=next(z for z in pairs if z['mode']=='equal' and z['subset']=='all' and all(z[k]==r[k] for k in ('task','seed','n','r')))
            assert r['receiver_ok']==q['eligible']
    assert all(r['digest']==prev[r['file']]['sha'] for r in read('prefix/sources'))
    for r in read('graph/advance'):
        if r['stage']=='held':
            q=[t for t in read('held/held') if all(t[k]==r[k] for k in ('split','seed'))]
            assert len(q)==2 and sum(int(t['N']) for t in q)==int(r['N']) and sum(int(t['correct']) for t in q)==int(r['hit'])
    assert all(r['digest']==next(z['digest'] for z in src if r['file']==z['file']) for r in read('held/sources'))
    print('PASS',n,'local tables;',len(src),'input files, 18 frozen C checkpoints; split counts and paired controls')
if __name__=='__main__':check()
