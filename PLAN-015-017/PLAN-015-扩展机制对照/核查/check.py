import csv
from statistics import mean
from pathlib import Path
def rows(f):
 with open(f+'.csv',encoding='utf-8-sig') as stream:return [{k:int(v) if v.isdigit() else v for k,v in r.items()} for r in csv.DictReader(stream)]
def index(t,s):
 z={tuple(r[k] for k in s.split()):r for r in t}
 assert len(z)==len(t)
 return z
def nat(name):return rows('../natural01/'+name)
prior=index(rows('prior'),'split seed arm')
hist=index(nat('full500'),'split seed arm')
assert len(hist)==len(prior)==84
for k,r in prior.items():
 assert all(hist[k][j]==v for j,v in r.items())
G=rows('../survey01/graphs')
assert len(set(r['gid'] for r in G))==len(G)==1436
s=index(nat('summary'),'task seed arm')
rnd=nat('rounds')
ctx=nat('contexts')
assert s.keys()==prior.keys()
for (task,sd,a),r in s.items():
 g=[q for q in G if q['task']==task]
 assert len(g)==(500 if task=='depth20' else 468)
 if task!='depth20':assert all(not 96<=q['gid']%1000000<128 for q in g)
 assert sum(q['n']-1 for q in g)==r['n']
 assert r['anchor_ok']+r['gained']-r['lost']==r['end']
 assert r['n']==r['anchor_ok']+r['gained']+r['bothbad']
 if task=='depth20':assert r['end']==hist[task,sd,a]['H']
 t=[q for q in rnd if (q['task'],q['seed'],q['arm'])==(task,sd,a)]
 z=[q for q in ctx if (q['task'],q['seed'],q['arm'])==(task,sd,a) and q['sample']=='all' and q['event']!='stable']
 assert all(q['n']==sum(b['n']-1 for b in g if b['H']>=q['t']) for q in t)
 for y in ['n','correct']:assert sum(q[y] for q in t)==sum(q[y] for q in z)
 assert sum(q['first'] for q in t)==r['ever_wrong']==sum(q['first_error'] for q in z)
for q in nat('paired'):
 for i in 'ab':
  assert sum(q[j+'_'+i] for j in ['both_ok','both_bad','a_only','b_only'])==s[q['task'],q['seed'],q[i]]['end']
  assert q[i+'_follow']<=q[i+'_err']<=q['same_danger']<=q[i+'_exposed']<=q['both_ok']
print("84 full500 matched prior; 1436 graphs, natural counts, pairs and phases reconciled")
for task in ['sparse','depth20']:
 for a in ['C','D1','D2','D3']:
  f=[r for (k,_,m),r in s.items() if task==k and m==a]
  print(task,a,'anchor,end,lost,gained,ever_wrong (pp total)',*[round(100*mean(q[c]/q['n'] for q in f),3) for c in ['anchor_ok','end','lost','gained','ever_wrong']])
  print('at matched previous round (new,down,stable):',*[round(mean(q['correct']/q['n']*100 for q in ctx if q['task']==task and q['arm']==a and q['event']==e and q['sample']=='common'),3) for e in ['new','due','stable']])
  if a=='C':continue
  q=[x for x in nat('paired') if x['task']==task and x['a']=='C' and x['b']==a]
  print('paired good; exposure (pp), same danger count, wrong|same danger (pooled)',*[round(100*mean(b[i+'_exposed']/b['both_ok'] for b in q),3) for i in 'ab'],sum(b['same_danger'] for b in q),*[round(100*sum(b[i+'_err'] for b in q)/max(1,sum(b['same_danger'] for b in q)),3) for i in 'ab'])
  for c in ['anchor_ok','end','lost','gained']:
   d=[100*(x[c]-s[task,x['seed'],'C'][c])/x['n'] for x in f]
   print(c,round(mean(d),3),sum(y>0 for y in d),end=' ')
  print()
