"""Independent offline audit of PLAN-016 experiment 113, revision c4950cd.
Read only, CPU only. No model training or dispatch. Run from the parent of
cross-round-information-contract, with --repo and --cache to override paths.
Historical spike-free sampling check uses the 7 D1 records for step 1876.
"""
import sys,os,hashlib,json,argparse,subprocess
from pathlib import Path
if not __debug__:
    raise RuntimeError("Do not run with -O")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
arg=argparse.ArgumentParser()
arg.add_argument("--repo",type=Path,default=Path.home()/".codex/worktrees/plan-016/cross-round-information-contract")
arg.add_argument("--cache",type=Path,default=Path(__file__).resolve().parent.parent/"cross-round-information-contract/tmp/plan014-stage1-wide-cache")
args=arg.parse_args()
cache=args.cache.resolve()
os.chdir(args.repo)
p=Path('PLAN-014')
e=Path('PLAN-016/EXPERIMENT-113')
sys.path[:0]=[str(e.resolve()),str(p.resolve())]
rev='c4950cd13c6d65fe166713e9f5b3a0ecd0fd7db0'
assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==rev
assert not subprocess.check_output(['git','status','--porcelain','--',str(e),str(p/'stage1_train.py')])
print('revision',rev)
import torch,numpy as np
print('torch',torch.__version__, 'numpy',np.__version__)
from unittest.mock import patch
import io, ast, build, difflib
patches={}
class Sink:
 def __init__(self,f):self.f=f
 def write(self,v):patches[self.f]=v
 def writelines(self,v):self.write("".join(v))
def readpin(path):return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
spec={"frozen_long.py":"ea34b9a9ef5d718a7a5321756b11bc73c43a2a5c8d2aba9f5e97a89a21348999","frozen_long_metrics.py":"6ed91c73c880b05ed463ee6cd51a9454b341c8d7a9f7e762ea413a3e07b16d06","frozen_long_probes.py":"caaea2b57b2a04cfc5e4ba4eb82bd3ed6153966db9dfe0fa63c4d30b6f3d6a2e","frozen_long_report.py":"b30c7bca8582a578411ba4df8db524e98782eac20bb984ee3d261672b07798b3","frozen_long_trace.py":"408608d09bba5d67a20691f3b1cb40d0f743ab0cdecd33c6a73833e6a13fa45d","graph_data.py":"1805839a3b13d96ce4b8613de22536c22cad0f7d7aef3748da9899a7f623b369","simulator.py":"12919898f8d23cdfcc835f9692d44c4e2d93562eebb18134b713b9e0eedeb0c9","stage1_codebook_eval.py":"37d63bec10832d08d86abe044722644739df98ea8c667c14e7e55c3e4e25211e","stage1_codebook_smoke.py":"ed8683c6c610d21e6f59ce2c0975faaddb8270192719c228cd4820981b2c39d6","stage1_data.py":"50735915d78c3ae99aa36cb43a7730cacc3ab2a546230cb7bf40c9f4dfa380e6","stage1_dispatch.py":"aea9edfd6945c9ab2959e892e8c11e535d344e7e7bcec37acbba0a78f9494557","stage1_eval.py":"cc39678702f7a4b75fa9365ee00d12c4b58634a82e528617fc2982802850ef54","stage1_extra.py":"1b9af7877f639eb14ffb83968fb7e5d01a9076f1d2b87f38d969d9fb1d9766d4","stage1_extra_dispatch.py":"496d79928bd24379f68b3492ff763e7631ba19e15ac425eeeef89a96b93d1a63","stage1_extra_frozen.py":"5b1e95f226ca73ecd3f13cdb7c75d5b8f3e3ea663afae1fe333cf6de9fc12f49","stage1_extra_run.py":"bfdcf04f9ca28e0c3323c22bc1209787c77512610ec0d574e2f15d6d6761cd4c","stage1_follow_hidden.py":"66c8661eb66c9dab7b809be39ed3581f282244bef4cfa6d2ae5d923ffc7df272","stage1_follow_inject.py":"e56e9115a0944008a47c934a4244ed9df6470338d8dcb2c1de55691fbe0fd546","stage1_follow_report.py":"b1751204b508a500bf96d3e9e6ee8394f40cd2d965dadb89dc5f2760284deef9","stage1_follow_rollout.py":"8f7c43f3c1cd07a316fbd4e3eddc2be5f8b1fd5d17f2c9ec76722f03bb95f9c5","stage1_followup.py":"133192ea51e53495f194a0eb3fba75999950ab290bf906f533dc215919c5eb3c","stage1_frozen.py":"4851af764bb7a7b49bd7122f1244e04db0fc8d51c740e2a18b8ec64e65b2df79","stage1_frozen_audit.py":"4a18ded2ea15301f5ceacc1e72133f8ccbd6c29f272e256756cdcd28e8b4572d","stage1_frozen_hidden.py":"c28193aab810eb218584cbad253405c46cbc1af0485c0135e57f1e8678d952f5","stage1_frozen_inject.py":"5c4faaba2113fde48b1de97e8332c54ec72f09bc8148a6c31e19fa0aceea7ef9","stage1_frozen_report.py":"8d154f3b6caa629c71c509a3396af6b8f730c58bac39a59ddfb777a0ab732886","stage1_frozen_rollout.py":"a4af98d487460146d2c9b6e2431fe8373ca20135c4a01347f7644bd8e8d1d30d","stage1_g1.py":"bca6c8b714e942280111419bf7a9f142952a2cab3411a9d8c6939ae4d6244e28","stage1_gradient_probe.py":"e88579de63dc1abfd84835be1772b8d19afc7f0fe2be968b730b5261f806930b","stage1_head_comparison.py":"68dbe5790a72edb12e9d190d5bcfdc7fabc04980c997c70147da72c532f20b37","stage1_local_comparison.py":"3412435d6f91a5b04943a7fa2ea400481403c73f74a930128a537eafe32d5599","stage1_model.py":"a569f832ff3a55c18e802ada5e45b486ce5ad62c76c41b228445eaa8754d4d2a","stage1_offset_probe.py":"68b4d5406637e7a0a7342d1e33816fd946486fa37de7a4c1c8601e15d2d32660","stage1_smoke.py":"0c92a45e0e335b6b55e34ae542cb570fbffdbb7ebd746ebb1f585dc347146f56","stage1_structural.py":"d1d392ba52de1be6b12911a1b131716066a2777691803aeb7471158edeb7ed93","stage1_train.py":"b07f0b9dafef2da1d05b7bfd79c7f96e5b49c70b0060f03ee15f142e9c0cdce7","stage1_wide_cache.py":"49c435f8142a95350f28caea4888695c7b4660075cf67f5a0dd64f0f4a1e7c2a"}
print('old evaluation hashes',len(spec),'mismatches',[k for k,h in spec.items() if not (p/k).exists() or readpin(p/k)!=h])
assert readpin(p/'stage1-smoke/wide-codebook/cache-audit.json')=='7c40ffa7027ad2b3d6c1cc79eba4190942069e8221b9a888538619d386821bbf'
oldopen=Path.open
def mockopen(self,*args,**kwargs):
 if args and args[0]=='x':return Sink(self.name)
 return oldopen(self,*args,**kwargs)
with patch.object(build,'sha',readpin),patch.object(Path,'open',mockopen):
 build.build()
print(patches['changes.diff'])
assert set(patches)=={'fit113.py','changes.diff'}
for f in [*e.glob('*.py'),*e.glob('ops/*.py')]:
 compile(f.read_text(),str(f),'exec')
print('compiled',len(list(e.glob('**/*.py'))),'files + generated training script')

from release import require_release,fingerprint
from types import SimpleNamespace
class FakePath:
    def __init__(self,paused,receipt):
        self.paused=paused
        self.receipt=receipt
    def __truediv__(self,k):
        if k=='PAUSE':return SimpleNamespace(exists=lambda:self.paused)
        assert k=='AUDIT_RELEASE'
        return SimpleNamespace(is_file=lambda:self.receipt is not None,read_text=lambda:self.receipt)
    def glob(self,pattern):return e.glob(pattern)
for paused,receipt in [(True,fingerprint(e)),(False,None),(False,"stale")]:
    try:require_release(FakePath(paused,receipt))
    except SystemExit:continue
    raise AssertionError("guard")
print("PASS simulated pause, absent and mismatched receipt")
import build
for name,h in build.PIN.items():
 data=(p/(name+'.py')).read_bytes().replace(b'\r\n',b'\n')
 assert hashlib.sha256(data).hexdigest()==h,name
 print(name,h[:9])
from stage1_data import CachedGraphs,collate
ref=json.loads((p/'stage1-smoke/wide-codebook/cache-audit.json').read_text(encoding='utf8'))['splits']
train=CachedGraphs(cache,'train',wide=True)
assert train.meta['payload_sha256']==ref['train']['payload_sha256'] and len(train)==20000
print('train hash:', train.meta['payload_sha256'])
from supervision import Policy, D1, masked_loss, round_loss
import random, torch,numpy as np
from collections import Counter
from types import SimpleNamespace as NS
from torch.nn import functional as F
torch.set_num_threads(2)
torch.manual_seed(133)
c=Counter()
seeds=[42,1234,7,2024,2025,2026,7777]
for seed in seeds:
 rng=random.Random(20000+seed)
 for j in range(32):
  samples=[train[i] for i in rng.sample(range(len(train)),32)]
  b=collate(samples)
  step=1876+round(j*4374/31)
  slack=2+j%5
  T=int(b.depth.max())+slack
  before=[f.clone() for f in (b.reached,b.distance,b.parents)]
  a,m,n=[pol.prepare(b,step,slack) for pol in (D1(seed),Policy(seed,"D2"),Policy(seed,"D3"))]
  assert a.groups==m.groups==n.groups
  x=np.zeros(m.skip.shape,dtype=bool);y=np.zeros_like(x)
  for t,slist in a.groups.items():
   for i,g,s in slist:
    q=samples[i]
    assert g==q.seed and s.target!=q.source and s.donor!=q.source
    c['events']+=1;c[s.phase]+=1;c[s.delta]+=1
    d=list(map(int,q.distance[min(t,q.depth)]))
    assert d[s.donor]-d[s.target]==s.delta
    d[s.target]=d[s.donor]
    edges=[(int(u),v,int(q.weights[v,k]),1<<k) for (v,k),u in np.ndenumerate(q.neighbors) if u>=0]
    for r in range(t+1,T+1):
     h=min(r,q.depth)
     nd=[-1]*len(d); opt=[0]*len(d);nd[q.source]=q.base
     for u,v,w,bit in edges:
      if v==q.source or d[u]<0: continue
      cost=d[u]+w
      if nd[v]<0 or cost<nd[v]:nd[v]=cost;opt[v]=bit
      elif cost==nd[v]:opt[v]|=bit
     for v,z in enumerate(nd):
      if v==q.source:continue
      gt=int(q.distance[h,v])
      last=int(q.distance[min(r-1,q.depth),v])
      x[r,:,i,v]=[(z<0)!=(gt<0),gt>=0 and gt!=z,gt>=0 and opt[v]!=int(q.parent_bits[h,v])]
      if gt>=0 and gt!=z:
       if v==s.target:c['target_return']+=1
       elif last==gt:y[r,:,i,v]=True;c['hold']+=1
       elif last<0:c['new']+=1
       else:c['revised']+=1
      if gt>=0 and z==gt and x[r,2,i,v]:c['parent_only']+=1
      if gt>=0 and z!=gt and not x[r,2,i,v]:c['dist_only']+=1
     d=nd
    assert n.hold_counts[g]==y[t+1:,1,i].sum(-1).tolist()==m.hold_counts[g]
  for ts in m.groups.values():
   for i,g,s in ts:
    if not y[:,:,i].any(): c['D3_no_mask']+=1
    if not x[:,:,i].any(): c['D2_no_mask']+=1
  c['hold_with_same_parents']+=int((y[:,2]&~x[:,2]).sum())
  assert all(torch.equal(u,v) for u,v in zip(before,[b.reached,b.distance,b.parents]))
  assert (m.skip.numpy()==x).all() and (n.skip.numpy()==y).all()
  c['batches']+=1;c['D2_dist']+=m.skipped[1];c['D2_pred']+=m.skipped[2];c['D2_reach']+=m.skipped[0]
  c['D3_all']+=n.skipped[1]
  if j%8: continue
  for r in range(1,T+1):
   label,reach,pred=b.target(r)
   valid=b.inputs.valid & ~b.inputs.source
   reached=valid & reach
   logits=[torch.randn(*valid.shape,requires_grad=True),torch.randn(*valid.shape,144,requires_grad=True),torch.randn(*pred.shape,requires_grad=True)]
   out=NS(reach_logit=logits[0],distance_logits=logits[1],pred_prob=logits[2].softmax(-1))
   for obj,ref in [(m,x),(n,y)]:
    got=obj.loss(r,out,b.inputs,b.target(r))
    keep=[mask & ~torch.from_numpy(ref[r,k]) for k,mask in enumerate([valid,reached,reached])]
    numer=[F.binary_cross_entropy_with_logits(logits[0][keep[0]],reach[keep[0]].float(),reduction='sum'),F.cross_entropy(logits[1][keep[1]],label[keep[1]].long(),reduction='sum'),-((out.pred_prob[keep[2]]*pred[keep[2]]).sum(-1)+1e-8).log().sum()]
    den=keep if obj is m else [valid,reached,reached]
    expect=sum(z/mask.sum().clamp_min(1) for z,mask in zip(numer,den))
    torch.testing.assert_close(expect,got,atol=3e-6,rtol=1e-6)
    for v,u in zip(torch.autograd.grad(expect,logits,retain_graph=True),torch.autograd.grad(got,logits,retain_graph=True)):
     torch.testing.assert_close(v,u,atol=1e-7,rtol=1e-5)
    c['round_loss_and_grad']+=1
print('PASS', c)
print('D1 log comparison, historical step 1876')

from torch.utils.data import DataLoader
import torch, random
from supervision import Policy,D1
torch.set_num_threads(2)
hist={"7":[2,288,[[1013943,1,0,6,-2],[1008251,2,7,8,1],[1009924,2,0,8,1],[1007919,3,14,13,5],[1010781,4,7,27,-5],[1007737,6,6,10,2],[1008108,8,11,4,-1],[1019751,9,1,28,5]]],"42":[2,288,[[1018305,1,17,8,2],[1002632,1,19,15,2],[1004020,5,12,5,2],[1013547,7,1,16,-2],[1017782,8,10,22,2],[1004071,8,4,11,-5],[1001876,9,2,4,-2],[1001278,9,16,0,1]]],"1234":[4,352,[[1000878,3,13,7,-2],[1008916,4,11,0,-5],[1016090,6,5,1,5],[1001663,7,6,8,1],[1009422,10,14,19,2]]],"2024":[2,288,[[1007950,2,12,16,2],[1015068,2,13,23,1],[1006729,3,13,5,-5],[1014734,3,11,3,1],[1014515,6,13,0,-1],[1009009,7,4,22,-2],[1012808,8,1,24,-2]]],"2025":[5,384,[[1018666,3,15,9,-5],[1005843,4,10,5,5],[1015619,5,13,27,-1],[1011756,7,1,13,-5],[1019062,10,5,0,-1],[1011154,10,15,9,-5],[1013408,12,17,13,1]]],"2026":[5,384,[[1013830,2,10,19,5],[1005542,4,7,15,-2],[1001559,5,3,13,-2],[1019906,6,14,8,-2],[1003990,6,8,2,1],[1002594,7,13,24,5],[1001488,8,12,13,-5],[1005074,11,9,25,-2],[1008035,12,12,2,1]]],"7777":[4,352,[[1001990,4,15,21,-5],[1018462,7,23,8,5],[1003255,7,10,6,-1],[1019286,8,4,21,-5],[1016234,8,2,3,-5],[1013055,10,8,19,2],[1019827,11,21,10,5]]]}
total=0
for seed,k in hist.items():
 seed=int(seed)
 gen=torch.Generator().manual_seed(seed)
 dl=DataLoader(range(len(train)),batch_size=32,shuffle=True,generator=gen)
 for _ in range(3):
  for ix in dl: pass
 ix=next(iter(dl))
 b=collate([train[int(i)] for i in ix])
 sr=random.Random(seed)
 for i in range(1876):sl=sr.randint(2,6)
 assert (sl,32*(int(b.depth.max())+sl-1))==tuple(k[:2])
 for pol in (D1(seed),Policy(seed,'D2'),Policy(seed,'D3')):
  assert pol.prepare(b,1875,sl)==None
  m=pol.prepare(b,1876,sl)
  events=[[g,t,s.target,s.donor,s.delta] for t in sorted(m.groups) for _,g,s in m.groups[t]]
  assert events==k[-1],(seed,events,k[-1])
 total+=len(events)
 print(seed,len(events), 'matched')
print('total',total)

print('CPU only, fixed random untrained weights')

from supervision import Policy,D1,round_loss
from stage1_model import ModelConfig,LoopModel
import torch
torch.set_num_threads(2)
torch.manual_seed(42)
cfg=ModelConfig("C","scalar_fourier",2,d_model=256,n_heads=4,distance_head_type="classification")
net=LoopModel(cfg).eval().requires_grad_(False)
b=collate(train[:32])
for slack in (2,6):
 T=int(b.depth.max())+slack
 baseline=[]
 for pol in (D1(42),Policy(42,'D2'),Policy(42,'D3')):
  inj=pol.prepare(b,1876,slack)
  def hook(t,d,r,h):
   assert not d.requires_grad and not r.requires_grad
   h.requires_grad_()
   replacement=inj(t,d,r,h)
   if t not in inj.groups:
    assert replacement is None
    return
   expected=[v.detach().clone() for v in (d,r,h)]
   grad0=torch.ones_like(h)
   for i,g,s in inj.groups[t]:
    for v in expected:v[i,s.target]=v[i,s.donor].clone()
    grad0[i,s.target]=0
   for v,u in zip(expected,replacement):assert torch.equal(v,u)
   grad=torch.autograd.grad(replacement[2].sum(),h,retain_graph=True)[0]
   assert torch.equal(grad,grad0)
   return replacement
  touched=[]
  for t,o in enumerate(net.rollout(b.inputs,T,state_hook=hook),1):
   inj.observe(t,o)
   target=b.target(t)
   loss0=round_loss(o,b.inputs,target)
   outs=(o.distance_logits,o.reach_logit,o.pred_prob,*o.state)
   if type(pol)==D1: baseline.append([a.detach().clone() for a in outs])
   else:
    assert all(torch.equal(x,y) for x,y in zip(baseline[t-1],outs))
    loss=inj.loss(t,o,b.inputs,target)
    if not inj.active[t]:assert torch.equal(loss0,loss)
    if inj.active[t]:touched.append(t)
    assert torch.isfinite(loss)
  diag=inj.diagnostics()
  print(slack,pol.settings["arm"],len(diag["transfers"]),diag.get("skipped"),touched)
  assert diag['transfers']
print('PASS hook routing, copy gradients and identical outputs at fixed weights')
