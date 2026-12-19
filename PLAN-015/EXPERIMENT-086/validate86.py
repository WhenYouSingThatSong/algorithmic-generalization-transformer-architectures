from pathlib import Path
from collections import Counter
import csv,hashlib
root=Path(__file__).resolve().parent
def get(f):return list(csv.DictReader((root/f).open()))
for d in ['base','head','switch','matched']:
    for line in (root/d/'checksums.txt').read_text().splitlines():
        f,n,h=line.split()
        assert hashlib.sha256((root/d/f).read_bytes()).hexdigest()==h
        assert len(get(d+'/'+f))==int(n)
a=get('base/episodes.csv')
def parse(s):return list(map(int,s.split()))
def add(k,**d):
    if k not in out:out[k]=[]
    out[k].append(d)
out={}
ep=[]
for j,r in enumerate(a):
    x,y,p=[parse(r[k]) for k in ('tokens','truth','pred')]
    assert len(x)==len(y)==len(p)==32 and min(x)>=1 and max(x)<=10
    val=x[0]
    for q,z in zip(x[1:],y):
        val=(val*q+1)%11
        assert val==z
    assert val==y[31] and int(r['id'])==j
    t=next((m+1 for m in range(31) if y[m]!=p[m]),32)
    assert t==int(r['t'])
    ep.append((x,y,p,t))
for u in range(1,33):
    s=[(y[u-1]==p[u-1],t==u) for _,y,p,t in ep]
    add('by_round',step=u,hit=sum(v[0] for v in s),first=sum(v[1] for v in s) if u<32 else '',N=len(a))
pairs=[r for r in get('base/pairs.csv') if r['kind']=='main']
assert len(pairs)==938
for r in pairs:
    i,b,t=map(int,(r['id'],r['peer'],r['t']))
    x,y,p,v=ep[i];X,Y,P,V=ep[b]
    assert t==v and 4<=t<=28 and p[t-1] not in y[t-2:t+1] and V>t and X[t]==x[t]
    assert (y[t-2]==y[t-1])==(Y[t-2]==Y[t-1])
    assert int(r['run3'])==(y[t:t+3]==p[t:t+3])
for role in ['id','peer']:
    for label in ['all','early','middle','late','same_value','unique_first']:
        seen=set();sub=[]
        for r in pairs:
            i,b,t=map(int,(r['id'],r['peer'],r['t']))
            if not dict(all=True,early=t<20,middle=20<=t<25,late=t>=25,same_value=ep[i][1][t-1]==ep[b][1][t-1],unique_first=b not in seen)[label]:continue
            seen.add(b)
            x,y,p,_=ep[int(r[role])]
            h=[u==v for u,v in zip(y[t:],p[t:])]
            sub.append(h)
        s=[v for v in sub if v[0]]
        add('horizon',role=role,group=label,N=len(sub),one=len(s),two=sum(v[1] for v in s),three=sum(all(v[:3]) for v in s),
            all_to31=sum(all(v[:-1]) for v in s),all_to32=sum(all(v) for v in s),end=sum(v[-1] for v in sub),
            gained32=sum(v[-1] and not v[-2] for v in sub),lost32=sum(v[-2] and not v[-1] for v in sub))
head=get('head/raw.csv')
for r in head:
    idx=int(r['i']);t=int(r['t']);u=t+int(r['shift'])
    x,y,p,_=ep[idx];v=parse(r['answers'])
    assert idx==int(pairs[int(r['pair'])][r['role']]) and len(v)==33-u
    if r['mode']=='native':assert v==p[u-1:]
for r in get('switch/raw.csv'):
    if r['mode']=='original':assert int(r['pred'])==ep[int(r['i'])][2][int(r['t'])]
for r in get('matched/cases.csv'):
    g=[int(r[k]) for k in ['old','prefix','mult','both']]
    assert len(set(g))==4
    s,w,m,n=[int(r[k]) for k in ['s','w','m','n']]
    assert g==[(z+1)%11 for z in [s*m,w*m,s*n,w*n]]
    x,y,p,_=ep[int(r['i'])];t=int(r['t'])
    assert s==y[t-1] and m==x[t+1]
    if r['role']=='peer':assert ep[int(r['i'])][3]>t
    else:assert p[t-1]==w and ep[int(r['i'])][3]==t
    if r['mode']=='original':assert int(r['pred'])==p[t]
print('PASS raw hashes, input, references, event and match rules, control replay and crossed values')
for k,rows in out.items():
    with (root/(k+'.csv')).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
