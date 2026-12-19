from pathlib import Path
import csv
from collections import defaultdict
def rows(z):
 return [{k:int(v) if v.isdigit() else v for k,v in r.items()} for r in csv.DictReader(open('../'+z+'.csv'))]
def group(t,fields):
 g=defaultdict(list)
 for a in t:g[tuple(a[i] for i in fields.split())].append(a)
 return g
def total(t,f):return sum(a[f] for a in t)
def timeline(t):return rows('timeline01/'+t)
ks='task seed arm'
s=group(rows('natural01/summary'),ks)
g=group(timeline('ever'),ks)
b=group(timeline('reach_back'),ks)
q=group(timeline('directions'),ks+' point')
for k,[r] in s.items():
 for j,m in [('n','n'),('fixed','anchor_ok'),('H','end'),('ever','ever_wrong')]:
  assert total(g[k],j)==r[m]
 for point in ['reach','first','finalized','H']:
  item,=q[k+(point,)]
  assert sum(item[z] for z in 'miss ghost high infeasible_low feasible_ahead'.split())==item['wrong']
  assert item['same_final']<=item['future'] and item['next_val']<=item['future']
 ar,=q[k+('reach',)]
 assert total(b[k],'n')==ar['wrong']==r['n']-total(g[k],'reach')
 assert total(b[k],'end_right')==ar['right_H']
 for w in b[k]:
  assert w['back']==w['back_same_truth']+w['only_truth_changed']+w['both_changed']
print("Timeline reconciled",len(s))
for a in ['C','D1','D2','D3']:
 z=[r for r in timeline('directions') if r['task']=='depth20' and r['arm']==a and r['point']=='reach']
 j=[r for r in timeline('reach_back') if r['task']=='depth20' and r['arm']==a]
 print(a,'reach correct %',round((1-total(z,'wrong')/total(z,'n'))*100,3))
 for t,keys in [(z,'wrong miss high infeasible_low feasible_ahead future same_final right_H'),(j,'back back_same_truth only_truth_changed both_changed relapse')]:print(*[(n,total(t,n)) for n in keys.split()])
print('D3 vs C, seed paired; reach, finalized, H')
for k in sorted(g):
 if k[2]=='D3' and k[0]=='depth20':
  d=g[k];c=g[k[:2]+('C',)]
  print(k[1],*[round(100*(total(d,a)-total(c,a))/total(d,'n'),2) for a in ['reach','fixed','H']])
