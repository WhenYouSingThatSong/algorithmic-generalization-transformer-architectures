from selection import *
import sys
base_dir=next(Path('..').glob('*/keys.csv')).parent
def data(f):return load(base_dir/(f+'.csv'))
def yes(r):return r in ['True','1']
k=group(data('keys'),'sid')
assert k.keys()==P.keys()
M=target_meta()
T=group(data('path'),'sid arm')
parts=Counter();ok=Counter();both=Counter()
for sid,Q in k.items():
 s=P[sid];o=s['owner'];j=s['section'];g=s['group']
 got={r['arm']:r for r in Q}
 assert len(got)==len(Q)
 assert set(got)==({'C','D1','D2','D3'} if o=='all' else {'D1','D3'} if o=='pair' else {o})
 assert all((int(r['y0']),int(r['y1']))==M[sid[0]] for r in Q)
 keep=all(not yes(r['disagree']) for r in Q)
 assert all(yes(r['aligned'])==keep for r in Q)
 parts[j]+=1;ok[j]+=int(keep)
 if not keep:continue
 curr={a:r['v0']==r['y0'] for a,r in got.items()}
 follow={a:r['fr1']==r['y1'] for a,r in got.items()}
 if j=='s2':
  assert (not curr[o])==(g.endswith('wrong'))
  if curr[o]:assert follow[o]==(not g.endswith('break'))
 elif j=='s3':
  t0,t1=int(s['initial']),int(s['t'])
  a,b=[sorted(T[sid[0],name],key=lambda r:int(r['t'])) for name in ('D1','D3')]
  assert [int(x['t']) for x in a]==list(range(t0,t1+2))==[int(x['t']) for x in b]
  assert a[0]['fr']!=a[0]['truth'] and b[0]['fr']!=b[0]['truth']
  assert (a[0]['fr']==b[0]['fr'])==('_same_' in g)
  assert all((p['fr']==p['truth'])==(q['fr']==q['truth']) for p,q in zip(a[:-1],b[:-1]))
  if not g.endswith('no_split'):
   assert follow['D1']!=follow['D3'] and follow[g.split('_')[-1]]
   both['overlap' if any(x['fr']==x['truth'] for x in a[:-1]) else 'first']+=1
  else:assert follow['D1']==follow['D3']
 elif j=='s4':
  assert curr['C'] and curr['D2']
  assert (yes(got['C']['upstream_ok']) and yes(got['D2']['upstream_ok']))==g.startswith('clean_')
  assert (follow['C'],follow['D2'])=={'C_bad':(False,True),'D2_bad':(True,False),'both_bad':(False,False),'keep':(True,True)}[g.split('_',1)[1]]
print(parts,ok,both)
for name in ['aligned','seedwise','by_reference','all']:
 if not (base_dir/(name+'.csv')).exists():continue
 R=data(name)
 for r in R:
  n,correct,orig,gain,loss,changed,edges,new,fix=[int(r[i]) for i in ['n','right','before','gained','lost','changed','edges','new','fixed']]
  assert correct==orig+gain-loss and gain+loss<=changed<=n and new+fix<=edges
  if r['mode']=='orig':assert new+fix+changed==0 and abs(float(r['dp']))<1e-6
 print(name,len(R))
