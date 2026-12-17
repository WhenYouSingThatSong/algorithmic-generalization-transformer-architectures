"""Read unchanged rows. No new predictions. Per-seed paired medians and capture checks."""
from common import *
with (new/'seq_v2/seq_cases.csv').open() as f: rows=list(csv.DictReader(f))
def compare(g,c,k):
    a=[float(z[c])-float(z[k]) for z in g if z[c] and z[k]]
    return len(a),med(a)
for task,seed,kind in sorted(set((r['task'],r['seed'],r['kind']) for r in rows)):
    g=[r for r in rows if (r['task'],r['seed'],r['kind'])==(task,seed,kind)]
    m,delta=compare(g,'move','control')
    n,a=compare(g,'cos','control_cos')
    put('paired',task=task,seed=seed,kind=kind,N=len(g),paired=m,delta=delta,return_pairs=n,angle_delta=a)
for f in sorted((new/'bf_full').glob('*.json')):
    r=json.loads(f.read_text())
    v=r['drift']
    assert r['exact_cpu_repeat']
    put('replication',split=r['split'],seed=r['seed'],N=r['through_H'][1],through=r['through_H'][0],H=v[0][0],plus10=v[10][0],plus100=v[100][0],denom=v[100][1])
flush()
for f in ('paired.csv','replication.csv'):
    print('---'+f)
    print((out/f).read_text(),end='')
