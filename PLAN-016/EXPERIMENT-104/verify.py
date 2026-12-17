"""Verify transferred tables against each other and the two earlier audits."""
import csv
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
for line in (HERE / 'SHA256SUMS').read_text().splitlines():
    digest, path = line.split()
    assert digest == hashlib.sha256((HERE / path).read_bytes()).hexdigest(), path
compile((HERE / 'natural.py').read_text(), 'natural.py', 'exec')


def data(path):
    with (HERE / (path + '.csv')).open(newline='') as f:
        return [{k: int(v) if v.isdigit() else v for k, v in row.items()} for row in csv.DictReader(f)]


size = dict(balance=84, curve=672, cohorts=420, history=336, pair=168,
            pressure=210, exposure=672, joint=168, encounter=168, onset=252)
tables = {k: data(k) for k in size}
assert all(len(tables[k]) == size[k] for k in size)
prior = data('../EXPERIMENT-100/first_break')
natural = data('../EXPERIMENT-101/natural')
assert len(natural) == 84 and len(prior) == 14
for old in natural:
    s, t, a = old['split'], old['seed'], old['arm']

    def get(name, **args):
        return [r for r in tables[name] if r['split'] == s and r['seed'] == t
                and all(r[k] == v for k, v in args.items())]

    def one(name, **args):
        r, = get(name, **args)
        return r

    b = one('balance', arm=a)
    assert b['start_bad'] + b['lost'] - b['gained'] == b['end_bad']
    assert b['start_bad'] + b['cw'] - b['wc'] == b['end_bad']
    assert b['recovered'] + b['bad_all'] == b['start_bad']
    assert b['n'] - b['start_bad'] == old['H'] and b['n'] - b['end_bad'] == old['final']
    h = one('history', phase='post', arm=a, start='common')
    for k, other in [('n','shared'), ('through','held'), ('first','broken'), ('back10','back10')]:
        assert h[k] == old[other], (s,t,a,k,h[k],old[other])
    assert h['n'] - h['endbad'] == old['last']
    co = one('cohorts', arm=a, phase='post', cohort='both_ok')
    assert co['end'] == old['pair_end'] and co['n'] == old['pair']
    assert sum(r['end'] for r in get('cohorts', arm=a, phase='post')) == old['final']
    for r in get('curve', arm=a):
        assert r['correct'] == old['H'] - r['lost'] + r['gained']
    for phase in ['pre','post']:
        own = one('history', phase=phase, arm=a, start='own')
        exp = get('exposure', phase=phase, arm=a)
        assert sum(row['first'] for row in exp) == own['first']
        assert sum(row['first_end_bad'] for row in exp) == own['endbad']
        assert own['back'] + own['never_back'] == own['first']
        assert own['never_back'] + own['back_endbad'] == own['endbad']
        if phase == 'post':
            assert own['endbad'] == b['lost'] and own['first'] == b['ever_lost']
            assert sum(row['all_errors'] for row in exp) == b['cw']
        if a not in ['C','D']:
            continue
        p, q = get('pair', phase=phase), get('pressure', phase=phase)
        for key in ['opps','cfirst','dfirst','tie','cwrong_end','dwrong_end','cwrong_100','dwrong_100']:
            assert sum(r[key] for r in p) == sum(r[key] for r in q)
        both = one('cohorts', arm=a, phase=phase, cohort='both_ok')
        for k in ['end','final']:
            col = a.lower() + ('wrong_end' if k == 'end' else 'wrong_100')
            # A node that stayed correct in both models through H has no pre-H break.
            if phase == 'pre' and k == 'final':
                assert sum(r[col] for r in q) <= both['n'] - both[k]
            else:
                assert sum(r[col] for r in q) == both['n'] - both[k]
        assert sum(r['tie'] for r in q) == one('joint', phase=phase, arm=a, zone='all')['n']
        onset = one('onset', phase=phase, arm=a, zone='all')
        assert onset['opps'] == sum(r['opps'] for r in q if r['zone'] in [a+'_only','both_diff','both_same'])
        assert onset['n'] == sum(r['n'] for r in get('onset',phase=phase,arm=a) if r['zone']!='all')
        for e in get('encounter', phase=phase):
            assert e['n'] == e['c_only'] + e['d_only'] + e['tie'] + e['neither']
        if phase=='post' and s != 'test_id':
            ref, = [r for r in prior if (r['split'],r['seed']) == (s,t)]
            assert sum(r[a.lower()+'first'] for r in p) == ref[a+'_first']
            assert sum(r['tie'] for r in p) == ref['tie_break']
            assert p[0]['opps'] == ref['clean_steps']
            assert p[0][a.lower()+'first'] == ref[a+'_first_clean']
print('Verified 11 hashes, 10 tables, 84 EXP-101 cases and 14 EXP-100 pairs.')
