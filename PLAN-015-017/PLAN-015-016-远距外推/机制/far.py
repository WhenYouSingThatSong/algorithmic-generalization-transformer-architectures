"""Frozen C/D1/D2/D3 E10. Reuse audited 088 site selection and model-loading path."""
from pathlib import Path
import sys,hashlib,json
here=Path(__file__).parent
prev=here.parent/'plan015-hidden-v1'
sys.path[:0]=[str(prev),'PLAN-014',str(here.parent/'extra1516v1')]
for fname,digest in [('shared.py','c4bd4320fa8a9e702ad2fa1fd51197b93cae401e66af316116d110bba6092a8f'),
                     ('common.py','eee6bf222de04651e53d0d593eff48c12ba0d3bbc5ccd8f58a95374186837364')]:
    assert hashlib.sha256((prev/fname).read_bytes()).hexdigest()==digest
from shared import arms,seeds,hard,teacher,ref,load,save,sha,target,out,collate,torch,np,csv,defaultdict,tables,monotonic
import common
from bench import readset
import shared
assert Path(shared.__file__).resolve().parent==Path(common.__file__).resolve().parent==prev.resolve()
script=here.parent/'extra1516v1'/'bench.py'
bench_hash=sha(script)
refs=['depth20','sparse']
farlist=['depth32','depth48','sparse128','sparse512']
focal=['depth32','sparse128']
def focus(k):return ('D1','D3') if k=='depth32' else ('C','D2')
def limit(k):return 64 if k in refs else 16
def horizon(k,e):return e.depth+(4 if k.startswith('depth') else 12)
def fp(e):
    h=hashlib.sha256()
    for x in [e.source,e.base,e.neighbors,e.weights,e.distance]:
        h.update(np.asarray(x,dtype='<i4').tobytes())
    return h.hexdigest()
def graphs_far(k):
    G=readset(k,all_graphs=True)[:limit(k)]
    assert len(G)==limit(k) and len(set(int(e.seed) for e in G))==len(G)
    if out.name!='pre01':
        lock=json.loads((here/'pre01/pin.json').read_text())
        assert lock['bench']==bench_hash and lock[k]==[[int(e.seed),fp(e)] for e in G]
    return G
def history(k,a,sd,L):
    with np.load(here/'obs01'/f'{a}-{sd}'/(k+'-hist.npz')) as f:
        return {e.seed:f[str(e.seed)] for e in L}
base=here.parent/'plan015-review088-v1'/'replay.py'
assert sha(base)=='1ed330c760f3c70155dcb667325da53196de1f808bff44e269d2006fcf146b99'
part=base.read_text()
exec('def paired('+part.split('def paired(')[1].split('def normal(')[0],common.__dict__)
def pairs(M,sd,k,G):
    cases=[r for e in G if (r:=common.choices(e,2)) is not None]
    if cases:common.paired(M,sd,k,cases,2)
    print('paired',k,len(cases),flush=True)
if __name__=='__main__':
    rows=[];lock=dict(bench=bench_hash);seen=set()
    for k in refs+farlist:
        G=graphs_far(k);lock[k]=[[int(e.seed),fp(e)] for e in G]
        for i,e in enumerate(G):
            assert e.neighbors.shape[1]==5 and e.distance.max()<144
            assert fp(e) not in seen,(k,e.seed,'duplicate')
            seen.add(fp(e))
            p=common.choices(e,2) if k in focal else None
            rows.append(dict(task=k,idx=i,g=e.seed,n=len(e.neighbors),H=e.depth,b=e.base,peak=e.distance.max(),novel=int((e.distance>=134).sum()),fold=(i%4 if k in refs else -1),
                paired=int(p is not None),**{f:(p[f] if p else -1) for f in ['u','v','fr','orig','delta','T']}))
        print(k,len(G),min(e.depth for e in G),max(e.depth for e in G),sum(r['paired'] for r in rows if r['task']==k),flush=True)
    save('pool.csv',rows);(out/'pin.json').write_text(json.dumps(lock))
