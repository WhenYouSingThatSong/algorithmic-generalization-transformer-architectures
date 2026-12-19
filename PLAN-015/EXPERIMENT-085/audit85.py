from pathlib import Path
import hashlib,csv
d=Path(__file__).resolve().parent
for k in ['scan','test','natural_final','fresh','recheck084']:
    for line in (d/k/'checksums.txt').read_text().splitlines():
        f,n,h=line.split()
        assert hashlib.sha256((d/k/f).read_bytes()).hexdigest()==h
        with (d/k/f).open() as z:rows=list(csv.DictReader(z))
        assert len(rows)==int(n)
        if f=='inputs.csv':
            assert all(1<=int(v)<=10 for r in rows for v in r['tokens'].split())
        if f=='trials.csv':
            assert all(len(set(r[c] for c in ('T','W','U')))==3 for r in rows)
            assert all(r['unchanged']=='1' for r in rows if r['recv']==r['don'])
            # W/T comparisons use exactly the same receivers. Check both before and after.
            for a in [-1,0]:
                for g in ['back','other','follows']:
                    v=[r for r in rows if r['shift']==str(a) and r['kind']==g and r['recv']=='orig']
                    def hit(place,don):
                        return {r['id']:r['pred']==r['T'] for r in v if r['place']==place and r['don']==don}
                    f1=hit('focus','T')
                    f2=hit('focus','W')
                    assert f1.keys()==f2.keys()
                    print(k,a,g,len(f1),sum(f1.values()),sum(f2.values()),sum(f1[i] and not f2[i] for i in f1),sum(f2[i] and not f1[i] for i in f1))
print('PASS hashes, input ranges, self-replays, paired cases')
