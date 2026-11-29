import argparse,os,numpy as np,torch,clrs
from torch import nn
from Simtransformer.simtransformer.model_base import TransformerEncoder
from Simtransformer.simtransformer.utils import EasyDict
def cfg(n,h,l,k):
 return EasyDict(dict(hidden_size=h,num_layers=l,num_heads=k,max_seq_len=n,pos_enc_type='NoPE',resid_pdrop=.1,attn_pdrop=.1,causal_attn=False,use_bias=True,use_layer_norm=True,use_pos_layer_norm=True,layer_norm_eps=1e-5,attention_type='softmax',q_k_v_o_proj_enabled=[True]*4,use_readout_proj=True,relpos_shift=0,relpos_win_size=n,relpos_embed_size=h,relpos_q_k_enabled=[True,True]))
def get(ps,n): return next(np.asarray(p.data) for p in ps if p.name==n)
def batch(b,d):
 s=get(b.features.inputs,'s').astype('float32');p=get(b.features.inputs,'pos').astype('float32');a=get(b.features.inputs,'adj').astype('float32')
 r=get(b.features.hints,'reach_h').astype('float32');y=get(b.features.hints,'pi_h').astype('int64')
 return torch.from_numpy(np.concatenate([s[...,None],p[...,None],a],-1)).to(d),torch.from_numpy(r).to(d),torch.from_numpy(y).to(d)
class M(nn.Module):
 def __init__(self,n,h,l,k):
  super().__init__();self.n=n;self.inp=nn.Linear(n+3,h);self.enc=TransformerEncoder(cfg(n,h,l,k));self.rh=nn.Linear(h,1);self.ph=nn.Linear(h,n);self.lat=nn.Linear(h,h)
 def step(self,x,state):
  z=self.enc(self.inp(torch.cat([x,state],-1)));q=torch.sigmoid(self.lat(z));b=(q>.5).float();z=z+self.lat(b-q);return self.rh(z).squeeze(-1),self.ph(z),torch.sigmoid(self.rh(z))
 def forward(self,x,L,c):
  st=x.new_zeros(x.size(0),x.size(1),1);o=[]
  for _ in range(L):
   r,p,st=self.step(x,st);o.append((r,p))
   if self.training and c: st=st*(torch.rand_like(st)>c)+torch.rand_like(st)*c
  return o
def main(a):
 d=torch.device('cuda' if torch.cuda.is_available() and not a.cpu else 'cpu');torch.manual_seed(a.seed);np.random.seed(a.seed);m=M(a.n,a.h,a.l,a.k).to(d);op=torch.optim.AdamW(m.parameters(),lr=a.lr)
 tr,_=clrs.build_sampler('bfs',seed=a.seed,num_samples=a.steps*a.bs,length=a.n);va,_=clrs.build_sampler('bfs',seed=a.seed+1,num_samples=a.vb*a.bs,length=a.n)
 for it in range(1,a.steps+1):
  x,r,y=batch(tr.next(a.bs),d);L=min(a.loops,r.shape[0]);o=m(x,L,a.corrupt);loss=sum(nn.functional.binary_cross_entropy_with_logits(z,r[t])+nn.functional.cross_entropy(q.reshape(-1,a.n),y[t].reshape(-1)) for t,(z,q) in enumerate(o))/L;op.zero_grad();loss.backward();op.step()
  if it==1 or it%a.log==0 or it==a.steps:
   m.eval();co=to=0
   with torch.no_grad():
    for _ in range(a.vb):
     x,r,y=batch(va.next(a.bs),d);o=m(x,min(a.loops,r.shape[0]),0);co+=(o[-1][1].argmax(-1)==y[min(a.loops,r.shape[0])-1]).sum().item();to+=y[0].numel()
   print('step',it,'loss',round(loss.item(),4),'pi_acc',round(co/to,3),flush=True);m.train()
 if a.ck: os.makedirs(os.path.dirname(a.ck) or '.',exist_ok=True);torch.save({'model':m.state_dict(),'n':a.n,'loops':a.loops},a.ck)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=8);p.add_argument('--loops',type=int,default=8);p.add_argument('--steps',type=int,default=100);p.add_argument('--bs',type=int,default=16);p.add_argument('--vb',type=int,default=2);p.add_argument('--h',type=int,default=128);p.add_argument('--l',type=int,default=2);p.add_argument('--k',type=int,default=8);p.add_argument('--lr',type=float,default=3e-4);p.add_argument('--corrupt',type=float,default=.05);p.add_argument('--seed',type=int,default=0);p.add_argument('--log',type=int,default=10);p.add_argument('--cpu',action='store_true');p.add_argument('--ck',default='checkpoints/clrs_bfs_recursive.pt');main(p.parse_args())