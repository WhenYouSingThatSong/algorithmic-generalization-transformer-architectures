"""Check independence by graph, sample counts, and E10 hashes against prior tables."""
from pathlib import Path
from collections import Counter
from statistics import mean
import csv,hashlib
p=Path('../../PLAN-015-扩展机制对照')
def load(f):
    with f.open(encoding='utf-8-sig') as s:return list(csv.DictReader(s))
history=p/'natural01/full500.csv'
graph=load(p/'survey01/graphs.csv')
raw=load(history)
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
pin={(q['arm'],q['seed']):q['sha256'] for q in raw}
assert len(pin)==len(set(pin.values()))==28
groups={(q['task'],int(q['gid'])):(int(q['n'])-1,int(q['H'])) for q in graph}
assert len(groups)==1436
if __name__=='__main__':
    print('FR registry',digest(history))
    assert digest(history)=='ac13cd00eefff1ae7e6bffbb35803489fb0dca53e3e0408c4c63d1d899f17844'
    for k in ['test_id','sparse','depth20']:
        for test in [True,False]:
            subset=[v for (t,g),v in groups.items() if t==k and (g%5==0)==test]
            print(k,'test' if test else 'fit',len(subset),sum(n for n,h in subset),sum(n*h for n,h in subset))
        assert all(q['sha256']==pin[q['arm'],q['seed']] for q in raw if q['split']==k)
    print('28 model digests, 1436 graphs')
