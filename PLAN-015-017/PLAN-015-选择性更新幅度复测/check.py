"""Check the local tables against file digests and the counts from independent training seeds."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,hashlib,json
p=Path(__file__).parent
arms='C TF-C D1 D2 D3'.split()
seeds=[7,42,1234,2024,2025,2026,7777]
def load(name):
    with (p/name).open() as f:
        return [{k:v if k in ('scope','split','arm','group') else int({'True':1,'False':0}.get(v,v)) for k,v in r.items()} for r in csv.DictReader(f)]
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def audit():
    hashes=json.loads((p/'manifest.json').read_text())
    for name in ['pair_pool.csv','pair_seed.csv','active_pool.csv','active_seed.csv','base.py','sites2.py','run2.py','summary.py']:
        assert sha(p/name)==hashes[name],name
    for mode in ['pair','active']:
        primary=mode=='pair'
        group=lambda r:tuple(r[k] for k in ('scope','split','arm','group','delta'))
        sample=load(mode+'_seed.csv')
        pool=load(mode+'_pool.csv')
        sets=defaultdict(set);sums=defaultdict(Counter);same=defaultdict(dict)
        for r in sample:
            k=group(r)
            assert r['seed'] not in sets[k] and r['seed'] in seeds
            sets[k].add(r['seed'])
            assert r['graphs']==r['N'] and r['N']>0
            if r['scope'] not in ('all','own'):
                same[k[:2]+k[3:]+(r['seed'],)][r['arm']]=r['N']
            for col,v in r.items():
                if col in ('seed','delta') or type(v)!=int:continue
                assert 0<=v<=r['N']
                sums[k][col]+=v
            if primary:
                assert r['both']<=min(r['hold'],r['update'])
                assert r['both']>=r['hold']+r['update']-r['N']
                assert r['both']+r['follow']+r['keep']<=r['N']
            elif r['scope']!='all':
                assert r['follow']+r['correct']<=r['N']
        assert all(set(s)==set(arms) and len(set(s.values()))==1 for s in same.values())
        assert set(sums)==set(map(group,pool)) and len(sums)==len(pool)
        for r in pool:
            for col,v in sums[group(r)].items():
                if col!='graphs':assert v==r[col]
            assert r['graphs']<=r['N']<=r['graphs']*7
            if r['scope'][:5]=='match' or r['scope']=='full4':
                k=group(r)
                for d in range(1,int(r['scope'][-1])+1):
                    assert sums[k[:-1]+(d if r['delta']>0 else -d,)]['N']==r['N']
        print(mode,len(sample),len(pool),'OK')
def table(mode,scope,group,cols,sgn=0,split=None,seed=0):
    rows=load(mode+('_seed.csv' if seed else '_pool.csv'))
    result=defaultdict(lambda:defaultdict(Counter))
    for r in rows:
        if (r['scope'],r['group'])!=(scope,group):continue
        if seed and r['seed']!=seed:continue
        if split and r['split']!=split:continue
        d=r['delta']
        if d*sgn<0:continue
        result[abs(d)][r['arm']].update({k:r[k] for k in cols.split()+['N']})
    return result
def show(mode,scope,group,cols,sgn=0,split=None,seed=0):
    x=table(mode,scope,group,cols,sgn,split,seed)
    print(mode,scope,group,cols,sgn,split,seed)
    for d in sorted(x):
        print(d,x[d]['C']['N'],*('/'.join(str(x[d][a][k]) for k in cols.split()) for a in arms))
if __name__=='__main__':
    audit()
    for scope in ['common','match4','full4']:
        show('pair',scope,'edge','both second twoTrue')
    show('pair','common','rewire','both second twoTrue')
    for kind in ['hold','update']:
        for s in [-1,1]:
            show('active','common',kind,'correct follow',s)
            show('active','match5',kind,'correct follow',s)
