import argparse,json,os,sys,time
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1])]
import numpy as np, torch
from torch import nn
import torch.nn.functional as F
import clrs
from encoder_config import cfg
from Simtransformer.simtransformer.model_base import TransformerEncoder

def fields(ps): return {p.name: np.asarray(p.data) for p in ps}
def unpack(batch,device):
 x,h,y=fields(batch.features.inputs),fields(batch.features.hints),fields(batch.outputs)
 cv=lambda a,d=torch.float32: torch.as_tensor(np.array(a,copy=True),dtype=d,device=device)
 return {'key':cv(x['key']), 'pos':cv(x['pos']), 'pred':cv(h['pred_h'],torch.long), 'i':cv(h['i']), 'j':cv(h['j']), 'lengths':cv(batch.features.lengths,torch.long), 'out':cv(y['pred'],torch.long)}

def teacher(b,t):
 idx=torch.arange(b['key'].shape[0],device=b['key'].device); tt=torch.minimum(torch.full_like(b['lengths'],t),b['lengths']-1)
 return b['pred'][tt,idx],b['i'][tt,idx],b['j'][tt,idx]
class Model(nn.Module):
 def __init__(self,group,hidden,layers,heads):
  super().__init__(); self.group=group;self.hidden=hidden
  self.node=nn.Linear(6,hidden); self.state=nn.Linear(2*hidden,hidden)
  c=cfg(128,hidden,layers,heads); c.resid_pdrop=.1;c.attn_pdrop=.1
  self.enc=TransformerEncoder(c); self.pred_head=nn.Linear(hidden,128);self.i_head=nn.Linear(hidden,128);self.j_head=nn.Linear(hidden,128);self.hidden_in=nn.Linear(hidden,hidden,bias=False)
 def initial(self,b):
  z=torch.zeros(b['key'].shape[0],b['key'].shape[1],self.hidden,device=b['key'].device)
  p=torch.eye(b['key'].shape[1],device=b['key'].device)[None].expand(b['key'].shape[0],-1,-1)
  i=torch.zeros_like(b['key']);i[:,0]=1;j=i.clone();return p,i,j,z
 def step(self,b,state):
  p,i,j,h=state;n=b['key'].shape[1]
  if p.shape[1] != n:
   p=p[:, :n, :n]; i=i[:, :n]; j=j[:, :n]
  idx=torch.arange(n,device=p.device)[None].float()/n
  base=self.node(torch.stack((b['key'],b['pos'],i,j,p.diagonal(dim1=-2,dim2=-1),torch.ones_like(i)), -1))
  # predecessor aggregation is sequence-state feedback
  x=self.state(torch.cat((base,p@base),-1)) + self.hidden_in(h)
  z=self.enc(x)
  pl=self.pred_head(z)[...,:n]; il=self.i_head(z).mean(1); jl=self.j_head(z).mean(1)
  return pl,il,jl,(pl,il,jl,z)
 def encode(self,pl,il,jl,z):
  p=pl.softmax(-1);i=il.softmax(-1);j=jl.softmax(-1)
  if self.group in ('A','B'):
   p=p+(F.one_hot(p.argmax(-1),p.shape[-1]).float()-p).detach();i=i+(F.one_hot(i.argmax(-1),i.shape[-1]).float()-i).detach();j=j+(F.one_hot(j.argmax(-1),j.shape[-1]).float()-j).detach()
  return p,i,j,z

def loss_fn(pl,il,jl,y,yi,yj):
 return F.cross_entropy(pl.flatten(0,1),y.flatten())+F.cross_entropy(il,yi.argmax(-1))+F.cross_entropy(jl,yj.argmax(-1))
def train_loss(m,b,corrupt=.05):
 state=m.initial(b);steps=int(b['lengths'].max())-1;total=0.
 for t in range(max(1,steps)):
  if m.group in ('A','B'): state=teacher_state(b,t,m)
  if m.group=='B' and torch.rand(())<corrupt: state=corrupt_state(state)
  pl,il,jl,nxt=m.step(b,state); y,yi,yj=teacher(b,t+1);total=total+loss_fn(pl,il,jl,y,yi,yj); state=teacher_state(b,t+1,m) if m.group in ('A','B') else m.encode(pl,il,jl,nxt[3])
 return total/max(1,steps)
def teacher_state(b,t,m):
 y,yi,yj=teacher(b,t);return F.one_hot(y,b['key'].shape[1]).float(),yi,yj,torch.zeros(b['key'].shape[0],b['key'].shape[1],m.hidden,device=b['key'].device)
def corrupt_state(s):
 p,i,j,h=s;mask=torch.rand(i.shape,device=i.device)<.5;n=p.shape[-1]; vals=torch.randint(n,i.shape,device=i.device);p=torch.where(mask[...,None],F.one_hot(vals,n).float(),p);return p,i,j,h
def dataset(length,seed,count,bs,device):
 s,_=clrs.build_sampler('insertion_sort',num_samples=count,seed=seed,length=length);return [unpack(s.next(min(bs,count-i)),device) for i in range(0,count,bs)]
@torch.no_grad()
def evaluate(m,data):
 m.eval();out=[]
 for b in data:
  st=m.initial(b);steps=max(1,int(b['lengths'].max())-1)
  for t in range(steps):pl,il,jl,st=m.step(b,st); st=m.encode(pl,il,jl,st[3])
  y,yi,yj=teacher(b,steps);eq=pl.argmax(-1)==y; out.append((int(eq.sum()),int(eq.numel()),int(eq.all(-1).sum()),len(eq)))
 a=np.array(out).sum(0);return {'pointer_acc':a[0]/a[1],'final_exact':a[2]/a[3],'graphs':int(a[3])}
def main(a):
 torch.manual_seed(a.seed);np.random.seed(a.seed);device=torch.device(a.device);torch.set_num_threads(2)
 if a.smoke:
  b=dataset(8,a.seed,4,2,device)[0];m=Model(a.group,a.hidden,a.layers,a.heads).to(device);l=train_loss(m,b);l.backward();assert torch.isfinite(l) and any(p.grad is not None and p.grad.abs().sum()>0 for p in m.parameters());print(json.dumps({'smoke':'PASS','group':a.group,'loss':float(l.detach())}));return
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);m=Model(a.group,a.hidden,a.layers,a.heads).to(device);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
 tr=dataset(32,a.seed+710003,50000,32,device)
 for ep in range(100):
  m.train();s=0
  for b in tr:opt.zero_grad();l=train_loss(m,b);l.backward();opt.step();s+=float(l.detach())
  if ep%10==0:print(json.dumps({'epoch':ep+1,'loss':s/len(tr)}),flush=True)
 torch.save({'model':m.state_dict(),'group':a.group,'seed':a.seed},out/'last.pt')
 res=[]
 for n in [32,64,128]:res.append({'n':n,**evaluate(m,dataset(n,910003,1024,16,device))})
 (out/'evaluation.json').write_text(json.dumps(res,indent=2));(out/'DONE').write_text('done\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--group',choices='ABC');p.add_argument('--seed',type=int,required=True);p.add_argument('--device',default='cuda');p.add_argument('--out',required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--hidden',type=int,default=256);p.add_argument('--layers',type=int,default=2);p.add_argument('--heads',type=int,default=16);main(p.parse_args())





