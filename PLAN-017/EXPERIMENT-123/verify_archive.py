"""Offline integrity checks for the small 123 archive. Standard library only."""
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_rows(name):
    with (HERE / name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def verify():
    meta = json.loads((HERE / 'run.json').read_text(encoding='utf-8'))
    old = HERE.parents[1] / 'PLAN-004/EXPERIMENT-032/results/c-basic-evaluation-audit.json'
    manifest = json.loads(old.read_text(encoding='utf-8'))
    assert {r['arm']:r['sha256'] for r in manifest['models']} == meta['models']
    files = dict(meta['files'])
    for r in read_rows('audit.csv'):
        # The archived audit script sits beside, not above, the result tables.
        if r['file'] != 'case_stats.csv':
            files[Path(r['file']).name] = r['sha256']
    for name, h in files.items():
        # The uploaded copies use Unix LF endings even on a Windows checkout.
        b = (HERE / name).read_bytes().replace(b'\r\n', b'\n')
        assert hashlib.sha256(b).hexdigest() == h, name
    data = {}
    for row in read_rows('counts.csv'):
        key = row.pop('arm'), row.pop('version'), int(row.pop('T')), int(row.pop('wait'))
        arm, version, T, wait = key
        assert key not in data and arm in meta['models'] and version in ['base','equal']
        assert T in (10,18,34,62) and wait in (0,T//2-1,T-3)
        a = data[key] = {k:int(v) for k,v in row.items()}
        assert a['n']==64 and 0<=a['nodes']<=8192
        assert all(0<=v<=64 for k,v in a.items()
                   if k not in ['nodes','same','same_lost','diff','follow','stay'])
        assert a['same_lost'] <= a['same'] and a['follow']+a['stay']<=a['diff']
        assert a['same']+a['diff']<=128
        if version=='equal':
            assert a['diff']==a['ref_alt_possible']==0
        assert a['start'] - a['lost'] + a['late'] == a['use']
        assert a['relapse'] <= a['back'] <= a['ever_lost'] <= a['start']
        assert a['lost'] <= a['ever_lost']
        assert a['early_z'] == a['z'] + a['fix'] - a['break_z']
        assert a['fix_lost_long_ok'] <= a['bad_z_lost_long_ok'] <= a['bad_z_lost'] <= a['lost']
        assert a['bad_z_lost_long_ok'] <= a['bad_z_u_only']
        assert 64-a['z']==sum(a['bad_z_'+k] for k in ('both_good','u_only','long_only','both_wrong'))
        if wait==0:
            assert a['ever_lost']==a['late']==a['break_z']==a['fix']==0
    assert len(data)==96
    assert read_rows('prefix.csv') == [{'contrasts':'4096', 'different':'0'}]
    groups = set()
    for row in read_rows('parents.csv'):
        arm,t=row.pop('arm'),int(row.pop('T'))
        assert (arm,t) not in groups
        groups.add((arm,t))
        p={k:int(v) for k,v in row.items()}
        batch=[a for (m,_,T,w),a in data.items() if arm==m and t==T and w>0]
        assert len(batch)==4 and p['n']==256
        assert p['late']==sum(a['late'] for a in batch)
        assert p['miss']==sum(a['n']-a['start'] for a in batch)
        assert p['blank']==sum(a['bad_start_empty'] for a in batch)
        assert p['first_hit_lost']==sum(a['n']-a['never']-a['use'] for a in batch)
        assert 0<=p['late_blank']<=min(p['late'],p['blank'])
        assert 0<=p['miss_matches_sum']<=p['miss_parent_valid']<=p['miss']
        assert p['miss_matches_sum']<=p['matches_sum']<=p['parent_valid']<=256
    assert len(groups)==16
    pairs=set()
    for row in read_rows('pairs.csv'):
        v,t = row.pop('version'),int(row.pop('T'))
        current = (row.pop('arm'),v,t,int(row.pop('wait')))
        reference = (row.pop('ref'),v,t,int(row.pop('ref_wait')))
        assert (current,reference) not in pairs
        pairs.add((current,reference))
        a,b=data[current],data[reference]
        p={k:int(v) for k,v in row.items()}
        assert p['pairs']==64 and p['s_win']+p['s_loss']<=p['s_pair']<=min(a['start'],b['start'])
        assert p['win']-p['loss']==a['z']-b['z']
        assert p['du_win']-p['du_loss']==a['use']-b['use']
        assert p['drop_win']-p['drop_loss']==b['lost']-a['lost']
    assert len(pairs)==136
    print('PASS', len(files), 'file hashes,',len(data),'cells,',len(pairs),'paired contrasts')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without python -O')
    verify()
