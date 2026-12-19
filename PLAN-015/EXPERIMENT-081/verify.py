from pathlib import Path
import csv,hashlib
def read(f):
    return list(csv.DictReader(Path(f).open(encoding='utf-8')))
def table(name):
    return read("tables/"+name+".csv")
def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()
s=set()
for line in Path('checksums.txt').read_text().splitlines():
    k,n,h=line.split()
    if k=='similarities':continue
    assert sha("tables/"+k+".csv")==h and len(table(k))==int(n)
    s.add(k)
assert len(table('files'))==90
for row in table('files'):
    f=row['file']
    program='dag_cpu.py' if f.startswith('DAG') else 'bf_replay.py' if f.startswith('BF') else 'seq.py'
    assert sha(program)==row['script'],f
for r in table('sequence'):
    a=next(a for a in read('../phase1/alignment.csv') if a['task']==r['task'] and a['seed']==r['seed'] and a['n']==r['n'] and a['split']=='test')
    assert a['hit']==r['mid'] and a['d']==r['delta']
p=[r for r in table('seq_events') if r['task']=='Poly' and r['relative']=='0']
assert sum(int(r['count']) for r in p)==120 and sum(int(r['back']) for r in p)==84
assert len(table('behaviors'))==23
for r in table('behaviors'):
    z={k:int(v) for k,v in r.items() if k not in ('task','split')}
    assert z['held']+z['initial_bad']+z['unreturned']+z['returned']+z['relapse']==z['nodes']
    assert z['next3']<=z['next']<=z['within3']<=z['paired']
assert all(int(r['diff'])==0 for r in table('files') if r['file'].startswith(('FSC','Poly','KG')))
assert sha('tables/local.csv')=='4a3eb23bace39c5a23e4541cc3e9989572b9a76717a26735042d4204094d923d'
for r in table("local"):
    if r['kind']=='any':
        a=next(a for a in table("change") if (a['seed'],a['split'],a['kind'])==(r['seed'],r['split'],'all'))
        assert (a['N'],a['larger_pre'],a['parents_before'])==(r['n'],r['higher'],r['exposed'])
assert sha('analyze.py')=='cb016cf9d2f979ab46e730a1dc9839cd7143c6f28b8c32338e053e4fe0b64f77'
s.add('local')
print('PASS',len(s),'CSV files, 90 capture receipts, historical alignments, event denominators')
