import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from causal_runtime import *
CONDITIONS=['canonical','alternative','invalid_distance','invalid_nonedge','counterfactual','placebo']
def data(n,split):
    with np.load(ROOT/'data'/f'n{n}_{split}.npz') as z:return {k:z[k] for k in z.files}
def natural(m,b):
    hist=[clone(m.initial(b))]
    for _ in range(4):hist.append(clone(m.feedback(*m.step(b,hist[-1]))))
    return hist
def inject(state,d,ids,condition):
    p,r,h=clone(state);ix=torch.arange(len(ids));t=torch.tensor(d['target'][ids]);n=p.shape[-1]
    k=d['canonical'][ids,d['target'][ids]] if condition=='canonical' else d['alternative'][ids] if condition in ['alternative','counterfactual','placebo'] else d[condition][ids]
    p[ix,t]=.1/(n-1);p[ix,t,torch.tensor(k,dtype=torch.long)]=.9;r[ix,t]=1
    return p,r,h
def metrics(state,b,dist,t):
    out=measure(state,b,dist,t);p=out['parent'];g,n=p.shape;gi=np.arange(g)[:,None];ni=np.arange(n)[None,:];a=b['adj'].numpy()
    out['node_parent_valid']=np.where(dist>0,(a[gi,ni,p]>.5)&(dist[gi,p]+1==dist),p==ni)
    return out

class PathHooks(Hooks):
    def __init__(self,m,t,path='normal'):
        self.path=path;super().__init__(m,t,False,[dict(site='parent_read',loop=5,mode='zero')] if path=='parent_read_off' else [])
    def node(self,module,args):
        x=args[0]
        if self.loop==5 and self.path in ['all_parent_off','available_feedback_off']:
            x=x.clone();x[:,:,4]=0
            if self.path=='available_feedback_off':x[:,:,2]=0
        return (x,)+args[1:]
    def bias(self,module,args):
        x=args[0]
        if self.loop==5 and self.path in ['edge_parent_off','all_parent_off','available_feedback_off']:
            x=x.clone();x[:,:,:,2]=0
        return (x,)+args[1:]
    def read(self,module,args):
        x=args[0];h=self.m.hidden
        if self.loop==5 and self.path in ['all_parent_off','available_feedback_off']:
            x=x.clone();x[:,:,2*h:3*h]=0
            if self.path=='available_feedback_off':x[:,:,3*h]=0
            return (x,)+args[1:]
        return super().read(module,args)
    def process(self,site,x):
        if site=='hidden_feedback' and self.loop==5 and self.path=='available_feedback_off':return torch.zeros_like(x)
        return super().process(site,x)

def gate_features(state,previous,b,loop):
    p,r,h=state;g,n=r.shape;ix=torch.arange(g)[:,None];nodes=torch.arange(n)[None,:].expand(g,-1);v,k=p.topk(2,dim=-1);pid=k[:,:,0];a=b['adj'];deg=a.sum(-1)/n;source=b['s'];degree=a.sum(-1).clamp_min(1)
    f=torch.stack([v[:,:,0],v[:,:,0]-v[:,:,1],-(p*p.clamp_min(1e-12).log()).sum(-1)/np.log(n),r,r[ix,pid],source,source[ix,pid],(pid==nodes).float(),a[ix,nodes,pid],deg,deg[ix,pid],(a@source.unsqueeze(-1)).squeeze(-1),(a@source.unsqueeze(-1)).squeeze(-1)[ix,pid],(a@r.unsqueeze(-1)).squeeze(-1)/degree,(pid!=previous).float(),torch.full_like(r,loop/12)],-1)
    return f.numpy()
def gate_probability(gate,features):
    z=(features-gate['mean'])/gate['scale'];v=z@gate['coef']+gate['intercept'];return 1/(1+np.exp(-np.clip(v,-50,50)))

@torch.no_grad()
def rollout(m,b,start,d,ids,path='normal',gate=None,policy='update',scope='node',mode='feedback',collect=False):
    t=d['target'][ids];g=len(ids);ix=torch.arange(g);tt=torch.tensor(t);dist=d['distance'][ids];state=clone(start);display=clone(start);previous=state[0].argmax(-1);hook=PathHooks(m,t,path)
    ms=[metrics(display,b,dist,t)];logs=[];margins=[];fs=[];labels=[];cached=[];gateprobs=[];probs=[start[0].numpy().copy()];reaches=[start[1].numpy().copy()]
    for loop in range(5,13):
        current=display if mode=='readout' else state;f=gate_features(current,previous,b,loop);cur=metrics(current,b,dist,t)
        if collect:fs.append(f);labels.append(cur['node_parent_valid'])
        if policy=='update':cache=np.zeros_like(cur['node_parent_valid']);score=np.zeros_like(cache,dtype=float)
        elif policy=='cache':cache=np.ones_like(cur['node_parent_valid']);score=np.ones_like(cache,dtype=float)
        elif policy=='oracle':cache=cur['node_parent_valid'];score=cache.astype(float)
        else:score=gate_probability(gate,f);cache=score>=gate['threshold']
        if scope=='graph':cache=np.repeat(cache.all(1)[:,None],cache.shape[1],1)
        cached.append(cache);gateprobs.append(score)
        hook.loop=loop;out=m.step(b,state);raw=m.feedback(*out);log=out[0][ix,tt].numpy().copy();logs.append(log)
        old=current[0].argmax(-1)[ix,tt].numpy();other=log.copy();other[np.arange(g),old]=-np.inf;margins.append(log[np.arange(g),old]-other.max(1))
        chosen=torch.where(torch.tensor(cache)[:,:,None],current[0],raw[0]);previous=current[0].argmax(-1)
        display=(chosen,raw[1],raw[2]);state=display if mode=='feedback' else raw
        ms.append(metrics(display,b,dist,t));probs.append(display[0].numpy().copy());reaches.append(display[1].numpy().copy())
    hook.close();result={k:np.stack([x[k] for x in ms],1) for k in ms[0]};result.update(parent_logits=np.stack(logs,1),old_parent_margin=np.stack(margins,1),cache_mask=np.stack(cached,1),gate_probability=np.stack(gateprobs,1))
    if collect:result.update(features=np.stack(fs,1),labels=np.stack(labels,1),probabilities=np.stack(probs,1),reach_probabilities=np.stack(reaches,1))
    return result
