"""Read archived trajectories from the original evaluation directory. Prints SHA256 and zlib/base64 CSV."""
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
w.writerow('split seed arm nodes H long_H long_H100 n_shared_right held_H unbroken_H held_12 n_shared_wrong back_H n_same same_back_H graphs_H_win graphs_H_tie graphs_100_win graphs_100_tie long_gain long_loss'.split())
def process(split,seed):
 stats=np.zeros((8,17),dtype=np.int64)
 with ExitStack() as ctx:
  data=ctx.enter_context(np.load('bank/'+split+'.npz'))
  files=[]
  for arm in arms:
   p=f'traces/{arm}_{seed}/{split}.npz'
   assert sha(p)==hashes[p]
   files.append(ctx.enter_context(np.load(p)))
  for idx,r in enumerate(csv.DictReader(open('bank/'+split+'.csv'))):
   k=r['seed'];s=int(r['source']);h=int(r['H'])
   y=data['z'+k][1:];v=np.arange(y.shape[1])!=s
   y=y[:,v];target=y[-1]
   first=(y==target).argmax(0)
   raw=np.stack([f[k][:,v] for f in files])
   at=raw[:,first,np.arange(len(first))]
   ok=raw==target
   start=(at[:4]==target)
   right=start.all(0); wrong=(~start).all(0); same=wrong&(at[:4]==at[0]).all(0)
   end=ok[:,h-1];later=ok[:,h+11]
   unbroken=(ok[:,:h]|(np.arange(h)[:,None]<first)).all(1)
   def cnt(a):return np.count_nonzero(a,axis=-1)
   def acc(j,value):stats[:,j]+=value
   acc(0,len(first));acc(1,cnt(end));acc(4,cnt(right));acc(5,cnt(end&right));acc(6,cnt(unbroken&right));acc(7,cnt(later&right))
   acc(8,cnt(wrong));acc(9,cnt(end&wrong));acc(10,cnt(same));acc(11,cnt(end&same))
   acc(12,cnt(end)>cnt(end[0]));acc(13,cnt(end)==cnt(end[0]))
   if idx<8:
    last=ok[:,h+99]
    acc(2,cnt(end));acc(3,cnt(last));acc(14,cnt(last)>cnt(last[0]));acc(15,cnt(last)==cnt(last[0]))
    acc(16,cnt(~end&last))
 for a,row in zip(arms,stats):
  rec=old[a,str(seed),split]
  assert list(row[:4])==[int(rec[i]) for i in ['n','H','long_H','long_H100']]
  w.writerow([split,seed,a,*row,row[2]+row[16]-row[3]])
for split in 'depth20 depth32 depth48 depth52 joint32 sparse sparse64 sparse128 sparse256 sparse512 sparse512b0 degree6 degree10'.split():
 for seed in [7,42,1234,2024,2025,2026,7777]:process(split,seed)
raw=out.getvalue().encode()
print(hashlib.sha256(raw).hexdigest())
print(base64.b64encode(zlib.compress(raw,9)).decode())
