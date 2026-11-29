"""Frozen-model hook and independent semantics; no backbone mutations."""
import os
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
import sys,time,json,hashlib
from pathlib import Path
import numpy as np
import torch
import yaml,matplotlib,pandas,seaborn
from scipy.linalg import logm
from sklearn.metrics.pairwise import cosine_similarity
from lightning.pytorch.utilities.parsing import AttributeDict
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[2]
sys.path[:0]=[str(REPO/'bfs_2x2_v1'),str(REPO)]
from models.looped_bfs import build_model,decode
torch.set_num_threads(2);torch.set_float32_matmul_precision('medium')

def digest(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def load_model(group,seed):
    p=REPO/'bfs_2x2_v1/runs'/f'4L384_{group}_seed{seed}'/'last.pt'
    saved=torch.load(p,map_location='cpu',weights_only=False);m=build_model(saved['config']);m.load_state_dict(saved['model'],strict=True);m.eval().requires_grad_(False)
    return m,saved['config'],dict(path=str(p),bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,weights_sha256=digest(m))
def batch(data,ids,adjkey='adj'):
    adj=torch.tensor(data[adjkey][ids],dtype=torch.float32);g,n=adj.shape[:2]
    s=torch.zeros(g,n);s[torch.arange(g),torch.tensor(data['source'][ids])]=1
    return dict(adj=adj,s=s,pos=torch.arange(n).float()[None].expand(g,-1)/n)
def clone(state):return tuple(x.clone() for x in state)
def measure(state,b,dist,target,canonical=None):
    p,r=decode(state);p=p.cpu().numpy();r=r.cpu().numpy();a=b['adj'].cpu().numpy()>.5
    g,n=p.shape;gi=np.arange(g)[:,None];ni=np.arange(n)[None,:]
    local=a[gi,p,ni]&(dist[gi,p]>=0)&(dist[gi,p]+1==dist)
    pv=np.where(dist>0,local,p==ni);valid=pv&(r==(dist>=0))
    chain=np.where(dist<=0,valid,False)
    for depth in range(1,int(dist.max())+1):
        mask=dist==depth;chain[mask]=(valid&chain[gi,p])[mask]
    return dict(node_valid=valid,target_valid=valid[np.arange(g),target],target_parent_valid=pv[np.arange(g),target],target_chain=chain[np.arange(g),target],graph_fs=valid.all(1),parent=p,target_parent=p[np.arange(g),target],reach=r)

class Hooks:
    def __init__(self,m,targets,capture=True,interventions=None,capture_full=False):
        self.m=m;self.targets=torch.as_tensor(targets);self.capture=capture;self.interventions=interventions or []
        self.loop=0;self.saved={};self.shapes={};self.handles=[];self.capture_full=capture_full
        self.handles.append(m.input.register_forward_pre_hook(self.read))
        self.handles.append(m.node.register_forward_pre_hook(self.node))
        self.handles.append(m.edge_bias.register_forward_pre_hook(self.bias))
        self.handles.append(m.enc.register_forward_hook(self.enc))
        for name,block in m.enc.blocks.items():
            self.handles.append(block.register_forward_pre_hook(self.input_hook(name+'_input')))
            self.handles.append(block.register_forward_hook(self.output_hook(name)))
            self.handles.append(block.attn.register_forward_hook(self.output_hook(name+'_attention')))
        if m.latent=='continuous':self.handles.append(m.hidden_input.register_forward_pre_hook(self.input_hook('hidden_feedback')))
    def process(self,site,x):
        idx=torch.arange(len(x));value=x[idx,self.targets];self.shapes[site]=list(x.shape)
        if self.capture and self.loop in [5,6]:self.saved[site,self.loop]=value.detach().cpu().numpy().copy()
        if self.capture_full and self.loop in [5,6]:self.saved[site,self.loop,'full']=x.detach().cpu().numpy().copy()
        for it in self.interventions:
            if it['site']!=site or it['loop']!=self.loop:continue
            if it.get('all_nodes',False):
                if it['mode']=='patch':x=torch.as_tensor(it['value'],dtype=x.dtype).clone()
                elif it['mode']=='zero':x=torch.zeros_like(x)
                else:raise ValueError('all-node mode')
                continue
            y=x.clone();t=torch.as_tensor(it.get('nodes',self.targets));v=x[idx,t]
            if it['mode']=='zero':y[idx,t]=0
            elif it['mode']=='patch':y[idx,t]=torch.as_tensor(it['value'],dtype=x.dtype)
            elif it['mode']=='delta':y[idx,t]=v+torch.as_tensor(it['value'],dtype=x.dtype)
            elif it['mode']=='identity':y[idx,t]=v
            else:raise ValueError(it['mode'])
            x=y
        return x
    def input_hook(self,site):
        def f(module,args):return (self.process(site,args[0]),)+args[1:]
        return f
    def output_hook(self,site):
        def f(module,args,out):return (self.process(site,out[0]),)+tuple(out[1:])
        return f
    def read(self,module,args):
        x=args[0];h=self.m.hidden;y=self.process('parent_read',x[:,:,2*h:3*h])
        if any(it['site']=='all_parent_routes' and it['loop']==self.loop for it in self.interventions):y=torch.zeros_like(y)
        out=x.clone();out[:,:,2*h:3*h]=y;return (out,)+args[1:]
    def node(self,module,args):
        x=args[0]
        if any(it['site']=='all_parent_routes' and it['loop']==self.loop for it in self.interventions):
            x=x.clone();x[:,:,4]=0
        return (x,)+args[1:]
    def bias(self,module,args):
        x=args[0]
        if any(it['site']=='all_parent_routes' and it['loop']==self.loop for it in self.interventions):
            x=x.clone();x[:,:,:,2]=0
        return (x,)+args[1:]
    def enc(self,module,args,out):return self.process('z',out)
    def close(self):
        for h in self.handles:h.remove()

@torch.no_grad()
def benchmark():
    m,c,info=load_model('D',42);rows=[]
    for n in [32,128]:
        with np.load(ROOT/'data'/f'n{n}_fit.npz') as z:d={k:z[k] for k in z.files}
        b=batch(d,[0]);state=m.initial(b)
        for _ in range(4):state=m.feedback(*m.step(b,state))
        start=time.monotonic();plain=m.step(b,state);seconds=time.monotonic()-start
        h=Hooks(m,d['target'][:1]);h.loop=5;hook=m.step(b,state);h.close()
        differences=[float((x-y).abs().max()) for x,y in zip(plain,hook)];assert max(differences)<1e-5
        rows.append(dict(n=n,batch=1,step_seconds=seconds,max_abs_diff=differences,shapes=h.shapes))
    assert digest(m)==info['weights_sha256']
    (ROOT/'BENCHMARK.json').write_text(json.dumps(rows,indent=2));print('BENCHMARK',json.dumps(rows),flush=True)
if __name__=='__main__':benchmark()
