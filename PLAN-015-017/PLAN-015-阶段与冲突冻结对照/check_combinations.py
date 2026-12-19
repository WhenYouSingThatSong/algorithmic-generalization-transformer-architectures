import csv
from collections import Counter
rows=list(csv.DictReader(open('tmp/plan015-timing088-v1/run01/active.csv')))
key=lambda r:tuple(r[k] for k in ['task','gid','seed','v','u','t','sign'])
bad={key(r) for r in rows if r['ok']=='0'}
q=[r for r in rows if key(r) not in bad and r['arm']=='D1' and r['moves']=='1' and r['case']=='wrong' and len({r['B1'],r['B2'],r['O']})==3]
print('two matched:')
for r in q:
 if r['M']==r['B2'] and r['seed']=='7': print(r)
for task in ['test_id','sparse']:
 for down in ['0','1']:
  f=[r for r in q if r['task']==task and r['down']==down]
  print(task,down,'B2 = target',sum(r['B2']==r['truth'] for r in f),'B2 changed',sum(r['B2']!=r['two'] for r in f))
  for sign in ['1','-1']:
   z=[r for r in f if r['sign']==sign]
   print('sign',sign,'n',len(z),'target',sum(r['truth']==r['M'] for r in z))
  print('correct/seed',Counter(r['seed'] for r in f if r['M']==r['truth']))
  print('one example',next(({k:r[k] for k in 'gid t v sign O truth B1 B2 M M2'.split()} for r in f if r['M']==r['truth']),None))
