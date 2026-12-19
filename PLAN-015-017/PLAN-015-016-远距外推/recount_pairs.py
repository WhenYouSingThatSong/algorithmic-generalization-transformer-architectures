"""Recheck shared counts and separate different pairs, misses and wrong distances."""
from pathlib import Path
import csv,json,numpy as np,hashlib,io,base64,zlib
from contextlib import ExitStack
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha('traces.sha256.json')=='97c9218e5a22dcd3039ded9c19aa3cfbf503ca658812f2c44c3fabf8c9188a24'
hashes=json.load(open('traces.sha256.json'))
arms='C D1 D2 D3 A C0 TF-A TF-C'.split()
old={(r['arm'],r['seed'],r['split']):r for r in csv.DictReader(open('counts.csv')) if r['subset']=='all'}
out=io.StringIO()
w=csv.writer(out,lineterminator='\n')
w.writerow('split seed arm cohort n C D'.split())
for split in 'depth20 depth32 depth48 depth52 joint32 sparse sparse64 sparse128 sparse256 sparse512 sparse512b0 degree6 degree10'.split():
 for seed in [7,42,1234,2024,2025,2026,7777]:
  from collections import defaultdict
  q=defaultdict(lambda:np.zeros(3,dtype=np.int64))
  with ExitStack() as ctx:
   data=ctx.enter_context(np.load('bank/'+split+'.npz'))
   files=[ctx.enter_context(np.load(f'traces/{arm}_{seed}/{split}.npz')) for arm in arms[:4]]
   for idx,r in enumerate(csv.DictReader(open('bank/'+split+'.csv'))):
    k=r['seed'];s=int(r['source']);h=int(r['H'])
    y=data['z'+k][1:];v=np.arange(y.shape[1])!=s
    y=y[:,v];target=y[-1]
    t=np.where(y!=target,np.arange(1,h+1)[:,None],0).max(0)
    a=np.stack([f[k][:,v] for f in files])
    z=a[:,t,np.arange(len(t))];b=z==target
    ends=a[:,h-1]==target
    never=((a[:,:h]==target)|(np.arange(h)[:,None]<t)).all(axis=1)
    def add(label,mask,test):
     q[arm,label]+=[mask.sum(),(mask&test[0]).sum(),(mask&test[j]).sum()]
    for j,arm in enumerate(arms[1:4],1):
     same=(z[j]==z[0])&~b[0]
     add('both_right',b[0]&b[j],never)
     add('both_wrong',~b[0]&~b[j],ends)
     add('same_wrong',same,ends)
     add('same_missed',same&(z[0]<0),ends)
     add('same_distance',same&(z[0]>=0),ends)
     add('four_right',b.all(axis=0),never)
     add('four_wrong',(~b).all(axis=0),ends)
     add('four_same',(~b).all(axis=0)&(z==z[0]).all(axis=0),ends)
     if idx<8:
      add('both_H_right',ends[0]&ends[j],a[:,h+99]==target)
      add('both_H_wrong',~ends[0]&~ends[j],a[:,h+99]==target)
      add('four_H_right',ends.all(axis=0),a[:,h+99]==target)
      add('four_H_wrong',(~ends).all(axis=0),a[:,h+99]==target)
  for (arm,label),counts in q.items():w.writerow([split,seed,arm,label,*counts])
raw=out.getvalue().encode()
print(hashlib.sha256(raw).hexdigest())
print(base64.b64encode(zlib.compress(raw,9)).decode())
