from pathlib import Path
import csv,hashlib
D=Path(__file__).resolve().parent
def read(f):
    with (D/f).open() as fp:return list(csv.DictReader(fp))
ep=read('base/episodes.csv')
pa=read('paths/raw.csv')
cases=read('matched/cases.csv')
v={int(r['i']):r for r in cases if r['role']=='id' and r['mode']=='prefix'}
def integers(s):return [int(a) for a in s.split()]
for k in ['prefix','mult','full']:
    group={m:{int(r['pair']):r for r in pa if r['mode']==m and r['key']==k} for m in dict.fromkeys(r['mode'] for r in pa)}
    assert len(v)==694
    for m,z in group.items():assert set(z)==set(v)
    for i in v:
        base=group['base'][i];edit=group['edited'][i]
        t=int(base['t']);truth=integers(base['truth']);new=integers(base['new'])
        assert integers(base['read'])==integers(ep[i]['pred'])[t:t+3]
        assert truth==integers(ep[i]['truth'])[t:t+3]
        assert all(a!=b for a,b in zip(truth,new))
        for m,z in group.items():
            assert z[i]['new']==base['new'] and z[i]['truth']==base['truth']
            assert integers(z[i]['read'])[0]==integers((edit if m in ['edited','eq_only','keep_next'] else base)['read'])[0]
    if k=='prefix':
        for i in sorted(v):
            t=int(group['base'][i]['t'])
            q={m:integers(z[i]['read']) for m,z in group.items()}
            if q['base'][:2]==integers(group['base'][i]['truth'])[:2] and q['edited'][:2]==integers(group['base'][i]['new'])[:2] and q['eq_only'][1]==q['base'][1] and q['next_only'][1]==q['edited'][1] and t>=20:
                print(ep[i]);print(v[i]);print(q);break
for d in ['base','switch','matched','head','end','paths','follow']:
    for line in (D/d/'checksums.txt').read_text().splitlines():
        f,n,h=line.split()
        assert hashlib.sha256((D/d/f).read_bytes()).hexdigest()==h and len(read(d+'/'+f))==int(n)
print("PASS event ID, truth, first read under all path interventions, hashes and counts")
