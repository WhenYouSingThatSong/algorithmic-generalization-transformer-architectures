"""Reconcile three resolutions of retained next-step transitions and count sign by seed."""
from probe import *
F=next(Path('..').glob('*/keys.csv')).parent
def read(f):return load(F/(f+'.csv'))
def combine(rows,by):
    return {k:tuple(total(q,c) for c in 'n right before gained lost changed edges new fixed'.split()) for k,q in group(rows,by).items()}
def first(rows):return [r for r in rows if r['d']=='1']
key='task section arm part pos mode'
A=first(read('aligned'));B=read('seedwise');C=read('by_reference')
assert combine(A,key)==combine(B,key)==combine(C,key)
k=idx(read('keys'),'sid arm')
s=idx(table('sel01/sites.csv'),'sid')
sub=defaultdict(list)
for (sid,a),x in k.items():
    if x['aligned'] not in ['1','True']:continue
    q=s[sid,];p=q['group'].split('_');j=q['section']
    part=p[-1] if j=='s2' else p[0]+'_'+p[-1] if j=='s3' else q['group']
    sub[q['task'],j,a,part,q['seed']].append(int(x['fr1']==x['y1']))
for r in B:
    g=tuple(r[t] for t in 'task section arm part seed'.split())
    if r['pos']=='0':
        assert len(sub[g])==int(r['n']) and sum(sub[g])==int(r['before'])
S=group(B,key)
out=[]
for r in A:
    z=S[tuple(r[t] for t in key.split())]
    v=[int(t['gained'])-int(t['lost']) for t in z]
    out.append({t:r[t] for t in key.split()+'n before right gained lost changed edges new fixed'.split()}|dict(seeds=len(z),up=sum(i>0 for i in v),down=sum(i<0 for i in v)))
for r in out:
    if r['section']=='s3' and r['part'] in ('early_split','late_split'):
        r['part']=r['part'].replace('_split','_no_split')
with open('next.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
print('counts agree',len(A),len(B),len(C))
