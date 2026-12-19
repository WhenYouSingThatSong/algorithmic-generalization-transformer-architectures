"""Independent recomputation of matched denominators and outcomes from the lossless records."""
import json,csv,lzma,hashlib,base64,sys
from pathlib import Path
import numpy as np
from collections import defaultdict,Counter
def rows(f):
 with open(f,encoding='utf-8-sig') as h:return list(csv.DictReader(h))
prior={(r['split'],r['arm'],int(r['seed'])):r['sha256'] for r in rows('prior.csv')}
sites=rows('../survey01/sites.csv')
out=[]
for file in sorted(Path('../packed').glob('*.json')):
 task=file.stem
 if task not in ('depth20','sparse','test_id'):continue
 table=json.loads(file.read_text())
 n,m,h=table['shape']
 x=np.frombuffer(lzma.decompress(base64.b64decode(table['delta'])),dtype='<i2').reshape(h,n,m).transpose(1,2,0).copy()
 x[1:]+=x[0]
 assert hashlib.sha256(x.tobytes()).hexdigest()==table['sha']
 lookup=[q for q in sites if q['task']==task]
 assert len(lookup)==m and n==28
 assert len(set(tuple(b) for b in table['cases']))==28
 for rec in table['receipts']:
  assert rec['model']==prior[task,rec['arm'],int(rec['seed'])] and rec['rows']==m
 J={k:i for i,k in enumerate(table['columns'])}
 array=lambda k:x[:,:,J[k]]
 assert np.all(array('sid')==[int(q['sid']) for q in lookup])
 assert np.all(array('ok')==array('supply')*array('local'))
 counts=defaultdict(Counter);prec=defaultdict(Counter)
 pairs=defaultdict(dict)
 for j,q in enumerate(lookup):
  if q['role']!='main': pairs[q['gid']][q['role']]=j
 for ix,(arm,seed) in enumerate(table['cases']):
  indices=[i for i,(a,b) in enumerate(table['cases']) if b==seed]
  valid=array('ok')[indices].all(axis=0)
  clean=valid & array('clean')[indices].all(axis=0)
  vals=x[ix]
  for sample,mask in [('all',np.ones(m,bool)),('own',array('ok')[ix]),('common',valid),('strict',clean)]:
   for j in np.flatnonzero(mask):
    q=lookup[j]
    if q['role']!='main':continue
    y,z=int(q['Y']),int(q['Z'])
    for c in ['raw','same','edge0','wrong','edge1']:
     pred=vals[j,J[c+'_out']]
     b1,b2=vals[j,J[c+'_B1']],vals[j,J[c+'_B2']]
     if sample!='all':
      assert (b1,b2)==((int(q['one']),int(q['two'])) if c in ('wrong','edge1') else (y,z))
     key=(arm,str(seed),sample,q['phase'],q['sign'],c)
     r=counts[key]
     r['n']+=1;r['true']+=int(pred==y);r['second']+=int(vals[j,J[c+'_second']]==z)
     r['one']+=int(pred==b1);r['two']+=int(pred==b2);r['keep']+=int(pred==vals[j,J['prior']])
     if q['legacy']=='1' and c in ('wrong','edge1'):
      k=prec[key+('legacy',)]
      k['n']+=1;k['true']+=int(pred==y);k['one']+=int(pred==b1);k['two']+=int(pred==b2);k['keep']+=int(pred==vals[j,J['prior']])
   for p in pairs.values():
    a,b=p['sibhold'],p['sibdown']
    if not (mask[a] and mask[b]):continue
    for c in ['raw','same','edge0','wrong','edge1']:
     assert vals[a,J[c+'_msg']]==vals[b,J[c+'_msg']] and vals[a,J[c+'_parent']]==vals[b,J[c+'_parent']]
     yes=[vals[j,J[c+'_out']]==int(lookup[j]['Y']) for j in (a,b)]
     r=prec[arm,str(seed),sample,str(int(int(lookup[b]['nopt'])>1)),c,'sib']
     r['n']+=1;r['hold']+=int(yes[0]);r['down']+=int(yes[1]);r['both']+=int(all(yes))
 for file,fields,subset in [('phase','arm seed sample phase sign case',counts),('distinct','arm seed sample phase sign case criterion',{k:v for k,v in prec.items() if k[-1]=='legacy'}),('siblings','arm seed sample tie case',{k[:-1]:v for k,v in prec.items() if k[-1]=='sib'})]:
  f=sorted(Path('..').glob('reports*/'+task+'-'+file+'.csv'))[-1]
  cached={tuple(q[k] for k in fields.split()):q for q in rows(f) if q.get('criterion','legacy')=='legacy'}
  assert set(subset)==set(cached)
  for k,c in subset.items():assert all(int(cached[k][j])==v for j,v in c.items()),(k,c,cached[k])
  print(task,file,len(subset),'ok')
 for key in ['legacy','sib']:
  for a in ['C','D1','D2','D3']:
   for c in ['wrong','edge1']:
    for f in ['all','own','common','strict']:
     cnt=sum((v for k,v in prec.items() if k[0]==a and k[2]==f and k[-2:]==(c,key)),Counter())
     out.append(dict(task=task,group=key,arm=a,case=c,sample=f,**{k:cnt[k] for k in ['n','true','one','two','keep','both','hold','down']}))
with open('recheck.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
