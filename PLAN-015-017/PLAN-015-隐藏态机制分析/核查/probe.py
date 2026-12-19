"""Check denominators and arithmetic using exported tables only."""
from prior import *
from collections import defaultdict
from statistics import median
expected={a['task']:a for a in load(Path('expected.csv'))}
def table(f):return load(Path('..')/f)
def idx(T,key):
    d={tuple(r[q] for q in key.split()):r for r in T}
    assert len(d)==len(T)
    return d
def group(T,key):
    d=defaultdict(list)
    for r in T:d[tuple(r[q] for q in key.split())].append(r)
    return d
def total(T,k):return sum(int(float(r[k])) for r in T)
def test():
    dr='obs01-review/'
    z=table(dr+'model.csv')
    assert len(z)==28 and all(pin[t['arm'],t['seed']]==t['sha'] for t in z)
    q=table(dr+'probe.csv')
    I=idx(q,'task arm seed label kind')
    L=group(table(dr+'lens.csv'),'task arm seed')
    assert len(L)==84
    for k,t in L.items():
        assert total(t,'n')==int(expected[k[0]]['lens'])
        assert all(int(j['n'])==int(j['wrong'])+int(j['lens2']) for j in t)
        for lab in ['truth','error']:
            for a in ['both','h','fields']:
                r=I[k+(lab,a)]
                assert all(int(r[c])==int(expected[k[0]][c]) for c in ['test','gtest','fit','gfit'])
        for a in ['both','h','fields']:
            if k+('back_fixed',a) in I:
                assert all(float(I[k+('back',a)][c])==sum(float(I[k+(b,a)][c]) for b in ['back_fixed','back_moved']) for c in ['test','test_pos'])
    print('mismatch',sum(total(t,'mismatch') for t in L.values()),sum(total(t,'n') for t in L.values()))
    for task in expected:
        t=[r for k,v in L.items() if k[0]==task for r in v]
        print(task,total(t,'mismatch'),total(t,'n'))
    res=[]
    for k,r in I.items():
        if k[0]=='test_id' or k[-1]!='both' or k[3] not in ('error','back','back_fixed','back_moved') or not r.get('ap'):continue
        h,f=[I[k[:-1]+(q,)] for q in ['h','fields']]
        assert all(f[v]==h[v]==r[v] for v in ['fit','test','test_pos','test_gpos'])
        res.append(dict(task=k[0],arm=k[1],seed=k[2],label=k[3],n=r['test'],positive=r['test_pos'],posgraphs=r['test_gpos'],
            rate=float(r['test_pos'])/float(r['test']),fields=float(f['ap']),h=float(h['ap']),both=float(r['ap']),delta=float(r['ap'])-float(f['ap'])))
    with open('probe_ap.csv','w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(res[0]));w.writeheader();w.writerows(res)
    for k,data in sorted(group(res,'task arm label').items()):
        print(*k,len(data),*(round(median(z[x] for z in data),4) for x in ['rate','fields','both','delta']),sum(r['delta']>0 for r in data),int(min(float(z['posgraphs']) for z in data)))
if __name__=='__main__':test()
