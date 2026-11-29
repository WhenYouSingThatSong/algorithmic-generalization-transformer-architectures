"""Frozen-weight, graph-disjoint, matched BFS activation steering pilot."""
import csv
from collections import deque
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

REPO = Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/algorithmic-generalization-transformer-architectures')
OUT = REPO / 'reports/bfs_steering_v1'
EXP = REPO / 'bfs_2x2_v1'
os.environ['CUDA_VISIBLE_DEVICES']='1'
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np
import torch
import torch.nn.functional as F
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lightning.pytorch.utilities.parsing import AttributeDict
from sklearn.metrics.pairwise import cosine_similarity
import seaborn
import pandas
from scipy.linalg import logm
sys.path[:0] = [str(EXP), str(REPO)]
from core.data import load_fixed, take
from models.looped_bfs import build_model, decode

CONDITIONS = ['canonical', 'alternative', 'invalid', 'pending']
SITES = ['parent_read', 'layer_0', 'layer_1', 'layer_2', 'layer_3', 'z', 'hidden_feedback']
ALPHAS = [0.1, 0.3, 0.6]


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False))


def csv_write(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ('NA' if v is None or (isinstance(v, float) and not math.isfinite(v)) else v) for k, v in row.items()})


def digest_model(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def independent_bfs(adj, source):
    """CPU queue BFS, independent of the model's production semantic verifier."""
    n = len(adj)
    distance = np.full(n, -1, dtype=np.int64)
    distance[source] = 0
    queue = deque([int(source)])
    while queue:
        u = queue.popleft()
        for v in np.flatnonzero(adj[u]):
            if distance[v] < 0:
                distance[v] = distance[u] + 1
                queue.append(int(v))
    return distance


def make_split(data, count, used, offset=0):
    selected, metadata = [], []
    for idx in range(offset, len(data['s'])):
        adj = data['adj'][idx].numpy() > .5
        source = int(data['s'][idx].argmax())
        fingerprint = hashlib.sha256(np.packbits(adj).tobytes()+source.to_bytes(4,'little')).hexdigest()
        if fingerprint in used:
            continue
        dist = independent_bfs(adj, source)
        canonical = data['out'][idx].numpy().astype(int)
        reachable = dist >= 0
        assert np.array_equal(reachable, data['final_reach'][idx].numpy() > .5)
        good = np.where(dist>0, adj[canonical, np.arange(len(dist))] & (dist[canonical]+1==dist), canonical==np.arange(len(dist)))
        assert good.all(), 'CLRS canonical parent fails independent BFS verification'
        candidates = []
        for target in np.flatnonzero(dist>=2):
            alternatives = np.flatnonzero(adj[:,target] & (dist==dist[target]-1) & (np.arange(len(dist))!=canonical[target]))
            if len(alternatives):
                candidates.append((int(target), int(alternatives[0])))
        if not candidates:
            continue
        target, alt = candidates[int(fingerprint[:8],16) % len(candidates)]
        selected.append(idx); used.add(fingerprint)
        metadata.append(dict(index=idx, graph_sha256=fingerprint, source=source, target=target,
                             alternative=alt, canonical=int(canonical[target]), depth=int(dist[target]),
                             indegree=int(adj[:,target].sum()), outdegree=int(adj[target].sum())))
        if len(selected)==count:
            break
    if len(selected)!=count:
        raise RuntimeError('Insufficient unique eligible graphs for the preregistered split')
    return torch.tensor(selected), metadata


def metadata_for(b, meta, repeat=1):
    adj = b['adj'].cpu().numpy()>.5
    sources = b['s'].argmax(-1).cpu().numpy()
    dist = np.stack([independent_bfs(a,s) for a,s in zip(adj,sources)])
    return dict(adj=np.tile(adj,(repeat,1,1)), dist=np.tile(dist,(repeat,1)),
                canonical=np.tile(b['out'].cpu().numpy(),(repeat,1)),
                target=np.tile(np.array([m['target'] for m in meta]),repeat),
                alternative=np.tile(np.array([m['alternative'] for m in meta]),repeat),
                source=np.tile(sources,repeat))


def verify(parent, reach, md):
    """Local shortest-path legality and actual target ancestry, without model labels."""
    count,n=parent.shape
    gi=np.arange(count)[:,None]; ni=np.arange(n)[None,:]
    safe=np.clip(parent,0,n-1)
    local=(parent>=0)&(parent<n)&md['adj'][gi,safe,ni]&(md['dist'][gi,safe]>=0)&(md['dist'][gi,safe]+1==md['dist'])
    local=np.where(md['dist']>0,local,(parent>=0)&(parent<n)&(parent==ni))
    joint=local&(reach==(md['dist']>=0))
    rows=np.arange(count); target=md['target']
    current=target.copy(); active=np.ones(count,bool); chain=np.ones(count,bool); visited=np.zeros((count,n),bool)
    for _ in range(n+1):
        if not active.any():break
        is_source=current==md['source']
        chain[active & is_source] &= (parent[rows[active & is_source],current[active & is_source]]==current[active & is_source]) & reach[rows[active & is_source],current[active & is_source]]
        active &= ~is_source
        if not active.any():break
        cycle=visited[rows,current]&active
        chain[cycle]=False;active[cycle]=False
        bad=active&(~local[rows,current] | ~reach[rows,current])
        chain[bad]=False;active[bad]=False
        visited[rows[active],current[active]]=True
        current[active]=safe[rows[active],current[active]]
    chain[active]=False
    return dict(target_valid=joint[rows,target], target_parent_valid=local[rows,target], target_chain_valid=chain,
                graph_semantic_fs=joint.all(-1), node_valid=joint,
                alternative_unchanged=parent[rows,target]==md['alternative'],
                alternative_semantic=joint[rows,target]&(parent[rows,target]!=md['canonical'][rows,target]),
                canonical_parent=parent[rows,target]==md['canonical'][rows,target])


def state_metrics(state, md):
    p,r=decode(state)
    return verify(p.cpu().numpy(),r.cpu().numpy(),md)


def verifier_self_test():
    adj=np.zeros((5,5),bool);adj[0,[1,2]]=True;adj[[1,2],3]=True
    dist=independent_bfs(adj,0)
    assert dist.tolist()==[0,1,1,2,-1]
    md=dict(adj=adj[None],dist=dist[None],canonical=np.array([[0,0,0,1,4]]),
            target=np.array([3]),alternative=np.array([2]),source=np.array([0]))
    reach=np.array([[True,True,True,True,False]])
    alternative=np.array([[0,0,0,2,4]])
    a=verify(alternative,reach,md)
    assert a['target_valid'][0] and a['target_chain_valid'][0] and a['graph_semantic_fs'][0] and a['alternative_semantic'][0]
    invalid=alternative.copy();invalid[0,3]=3
    assert not verify(invalid,reach,md)['target_valid'][0]
    upstream=alternative.copy();upstream[0,2]=2
    a=verify(upstream,reach,md)
    assert a['target_parent_valid'][0] and not a['target_chain_valid'][0] and not a['graph_semantic_fs'][0]


class Hooks:
    def __init__(self, model, targets, capture=False, intervention=None):
        self.model=model;self.targets=targets;self.capture=capture;self.intervention=intervention
        self.loop=0;self.features={};self.shapes={};self.handles=[]
        self.handles.append(model.input.register_forward_pre_hook(self.read_hook))
        for name, block in model.enc.blocks.items():
            self.handles.append(block.register_forward_hook(self.layer_hook(name)))
        self.handles.append(model.enc.register_forward_hook(self.z_hook))
        if model.latent=='continuous':
            self.handles.append(model.hidden_input.register_forward_pre_hook(self.hidden_hook))

    def process(self, site, x):
        idx=torch.arange(len(x),device=x.device)
        target=x[idx,self.targets]
        self.shapes[site]=list(x.shape)
        if self.capture and self.loop in (5,6):
            self.features[(site,self.loop)]=target.detach().cpu().numpy().copy()
        it=self.intervention
        if it is None or it['site']!=site or it['loop']!=self.loop:
            return x
        y=x.clone()
        if it.get('patch') is not None:
            y[idx,self.targets]=torch.as_tensor(it['patch'],device=x.device,dtype=x.dtype)
        else:
            delta=torch.as_tensor(it['direction'],device=x.device,dtype=x.dtype)*(it['alpha']*it['rms']*math.sqrt(x.shape[-1]))
            y[idx,self.targets]=target+delta
        return y

    def read_hook(self,module,args):
        x=args[0];h=self.model.hidden
        read=x[:,:,2*h:3*h]
        changed=self.process('parent_read',read)
        if changed is read:return None
        result=x.clone();result[:,:,2*h:3*h]=changed
        return (result,)+args[1:]

    def layer_hook(self,site):
        def call(module,args,output):
            return (self.process(site,output[0]),)+tuple(output[1:])
        return call

    def z_hook(self,module,args,output):return self.process('z',output)
    def hidden_hook(self,module,args):return (self.process('hidden_feedback',args[0]),)+args[1:]
    def close(self):
        for h in self.handles:h.remove()


@torch.no_grad()
def prepare(model,b,meta):
    natural=model.initial(b)
    for _ in range(4):natural=model.feedback(*model.step(b,natural))
    batch={k:torch.cat([v]*4,dim=1 if k in ('pi','reach') else 0) for k,v in b.items()}
    states=tuple(torch.cat([v.clone() for _ in range(4)]) for v in natural)
    g=len(meta);n=b['s'].shape[1];idx=torch.arange(g,device=b['s'].device)
    targets=torch.tensor([m['target'] for m in meta],device=b['s'].device)
    alt=torch.tensor([m['alternative'] for m in meta],device=b['s'].device)
    parents=[b['out'][idx,targets],alt,targets,targets]
    for c in range(4):
        j=idx+c*g
        states[0][j,targets]=F.one_hot(parents[c],n).float()
        states[1][j,targets]=0. if c==3 else 1.
    assert all(torch.equal(states[2][:g],states[2][i*g:(i+1)*g]) for i in range(1,4))
    md=metadata_for(b,meta,4)
    labels=state_metrics(states,md)['target_valid'].reshape(4,g)
    assert labels[:2].all() and not labels[2:].any()
    return dict(batch=batch,state=states,md=md,targets=targets.repeat(4),g=g,natural=natural,original=b,meta=meta)


@torch.no_grad()
def run(model,pack,intervention=None,capture=False,last=12,hooks=True):
    state=tuple(x.clone() for x in pack['state'])
    hook=Hooks(model,pack['targets'],capture,intervention) if hooks else None
    metrics=[state_metrics(state,pack['md'])]
    labels={}
    try:
        for loop in range(5,last+1):
            labels[loop]=metrics[-1]['target_valid'].copy()
            if hook:hook.loop=loop
            state=model.feedback(*model.step(pack['batch'],state))
            metrics.append(state_metrics(state,pack['md']))
        result={k:np.stack([m[k] for m in metrics]) for k in metrics[0]}
        return result,(hook.features if hook else {}),labels,(hook.shapes if hook else {})
    finally:
        if hook:hook.close()


def balanced_accuracy(y,pred):
    if not y.any() or y.all():return None
    return float(.5*(pred[y].mean()+(~pred[~y]).mean()))


def build_direction(x,y,g,method):
    if min(int(y.sum()),int((~y).sum()))<8:return None
    positive=x[y].mean(0);negative=x[~y].mean(0)
    pairs=[]
    for i in range(g):
        inds=np.arange(4)*g+i
        good=x[inds[y[inds]]];bad=x[inds[~y[inds]]]
        if len(good) and len(bad):pairs.append(good.mean(0)-bad.mean(0))
    if len(pairs)<8:return None
    if method=='difference_of_means':direction=positive-negative
    elif method=='matched_difference':direction=np.mean(pairs,axis=0)
    else:
        mean=x.mean(0);std=np.maximum(x.std(0),1e-5)
        z=(x-mean)/std;z=np.column_stack([z,np.ones(len(z))]).astype(np.float64)
        weights=np.where(y,.5/y.sum(),.5/(~y).sum())*len(y)
        reg=np.eye(z.shape[1]);reg[-1,-1]=0
        beta=np.linalg.solve(z.T@(z*weights[:,None])+reg,z.T@(weights*(2*y.astype(float)-1)))
        direction=beta[:-1]/std
        bias=float(beta[-1]-mean@direction)
    norm=float(np.linalg.norm(direction))
    if not math.isfinite(norm) or norm<1e-9:return None
    if method!='linear_probe':bias=float(-.5*(positive+negative)@direction)
    if (positive-negative)@direction<0:direction=-direction;bias=-bias
    return dict(direction=direction/norm, threshold=-bias/norm, rms=float(np.sqrt(np.mean(x[y]**2))),
                matched_graphs=len(pairs), positive=int(y.sum()),negative=int((~y).sum()))


def objective(metrics,g):
    valid=metrics['target_valid'][1:].reshape(8,4,g)
    return float(valid[:,2:].mean()-(1-valid[:,:2]).mean()),float(valid[-1,:2].mean())


def probe_rows(model_name,candidates,features,labels,meta,split):
    out=[];g=len(meta)
    for c in candidates:
        key=(c['site'],c['loop']);x=features[key];y=labels[c['loop']]
        score=x@c['direction']-c['threshold'];pred=score>=0
        subsets={'all':np.ones(len(y),bool),'canonical_vs_invalid':np.repeat([True,False,True,False],g),
                 'alternative_vs_invalid':np.repeat([False,True,True,False],g),
                 'without_pending':np.repeat([True,True,True,False],g)}
        depths=np.tile(np.array([m['depth'] for m in meta]),4)
        for d in np.unique(depths):subsets[f'depth_{d}']=depths==d
        for label,mask in subsets.items():
            out.append(dict(model=model_name,group=model_name.split('_')[1],seed=42,n=128,split=split,
                            method=c['method'],site=c['site'],loop=c['loop'],stratum=label,
                            observations=int(mask.sum()),positive=int(y[mask].sum()),negative=int((~y[mask]).sum()),
                            balanced_accuracy=balanced_accuracy(y[mask],pred[mask]),
                            canonical_mean_score=float(score[:g].mean()),alternative_mean_score=float(score[g:2*g].mean())))
    return out


def metric_rows(model_name,control,metrics,g,selected,oracle=False):
    result=[]
    for ci,condition in enumerate(CONDITIONS):
        s=slice(ci*g,(ci+1)*g)
        initial=metrics['target_valid'][0,s];initial_nodes=metrics['node_valid'][0,s]
        for k in range(len(metrics['target_valid'])):
            now=metrics['target_valid'][k,s]
            prev=metrics['target_valid'][max(0,k-1),s]
            row=dict(model=model_name,capacity='4L384',group=model_name.split('_')[1],seed=42,n=128,
                     control=control,condition=condition,loop=k+4,graphs=g,site=selected['site'],
                     intervention_loop=selected['loop'],alpha=selected['alpha'],oracle_assisted=oracle,
                     initial_valid=int(initial.sum()),initial_invalid=int((~initial).sum()),
                     invalid_to_valid=int((~initial&now).sum()),valid_to_invalid=int((initial&~now).sum()),
                     dirty_semantic_recovery=float(now[~initial].mean()) if (~initial).any() else None,
                     clean_semantic_retention=float(now[initial].mean()) if initial.any() else None,
                     regression_rate=float((~now[initial]).mean()) if initial.any() else None,
                     adjacent_invalid_denominator=int((~prev).sum()) if k else None,
                     adjacent_valid_denominator=int(prev.sum()) if k else None,
                     adjacent_invalid_to_valid=int((~prev&now).sum()) if k else None,
                     adjacent_valid_to_invalid=int((prev&~now).sum()) if k else None,
                     target_valid_count=int(now.sum()),target_parent_validity=float(metrics['target_parent_valid'][k,s].mean()),
                     parent_chain_validity=float(metrics['target_chain_valid'][k,s].mean()),
                     graph_semantic_fs=float(metrics['graph_semantic_fs'][k,s].mean()),
                     initially_valid_nodes=int(initial_nodes.sum()),
                     initially_valid_node_retention=float(metrics['node_valid'][k,s][initial_nodes].mean()) if initial_nodes.any() else None,
                     alternative_parent_unchanged=float(metrics['alternative_unchanged'][k,s].mean()) if condition=='alternative' else None,
                     alternative_parent_semantic_retention=float(metrics['alternative_semantic'][k,s].mean()) if condition=='alternative' else None)
            result.append(row)
    return result


def paired_interval(a,b):
    delta=np.asarray(a,dtype=float)-np.asarray(b,dtype=float)
    rng=np.random.default_rng(20261127)
    boot=delta[rng.integers(0,len(delta),size=(1000,len(delta)))].mean(1)
    return float(delta.mean()),float(np.quantile(boot,.025)),float(np.quantile(boot,.975))


def choose_device():
    info=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    free,util=map(int,info.strip().split(','))
    apps=subprocess.check_output(['nvidia-smi','-i','1','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    other_apps={int(p.strip()) for p in apps.splitlines() if p.strip().isdigit()}-{os.getpid()}
    if other_apps or free<14000 or util>=50:
        raise RuntimeError('RESOURCE_BLOCKED: GPU1 is occupied; no existing process was stopped')
    os.environ['CUDA_VISIBLE_DEVICES']='1'
    torch.cuda.set_per_process_memory_fraction(.15)
    return torch.device('cuda')


def one_model(group,device,splits,manifest):
    name=f'4L384_{group}_seed42';folder=OUT/name;folder.mkdir(exist_ok=True)
    print('MODEL_START',name,flush=True)
    checkpoint=EXP/'runs'/name/'last.pt'
    file_stat=checkpoint.stat()
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert saved['config']['group']==group and saved['config']['capacity']=='4L384'
    model=build_model(saved['config']);model.load_state_dict(saved['model'],strict=True)
    del saved
    model.eval().requires_grad_(False);before=digest_model(model);model.to(device)
    packs={key:prepare(model,take(data,ids,device),meta) for key,(data,ids,meta) in splits.items() if key!='evaluation'}
    fit_result,fit_features,fit_labels,shapes=run(model,packs['fit'],capture=True,last=6)
    tune_baseline,tune_features,tune_labels,_=run(model,packs['selection'],capture=True)
    np.savez_compressed(folder/'development_activations.npz',
                        **{f'fit/{s}/{l}':v for (s,l),v in fit_features.items()},
                        **{f'selection/{s}/{l}':v for (s,l),v in tune_features.items()},
                        **{f'fit_labels/{l}':v for l,v in fit_labels.items()},
                        **{f'selection_labels/{l}':v for l,v in tune_labels.items()})
    no_hooks,_,_,_=run(model,packs['selection'],hooks=False)
    assert all(np.array_equal(tune_baseline[k],no_hooks[k]) for k in no_hooks),'Hook baseline mismatch'
    hidden_difference=None
    if group in 'CD':
        x=fit_features[('hidden_feedback',5)].reshape(4,packs['fit']['g'],-1)
        hidden_difference=float(np.max(np.abs(x-x[:1])))
        assert hidden_difference==0
    candidates=[]
    for site in SITES:
        for loop in (5,6):
            key=(site,loop)
            if site=='hidden_feedback' and (group not in 'CD' or loop==5):continue
            for method in ['difference_of_means','matched_difference','linear_probe']:
                c=build_direction(fit_features[key],fit_labels[loop],packs['fit']['g'],method)
                if c:
                    c.update(site=site,loop=loop,method=method)
                    y=tune_labels[loop];pred=tune_features[key]@c['direction']>=c['threshold']
                    c['selection_ba']=balanced_accuracy(y,pred)
                    candidates.append(c)
    if not candidates:raise RuntimeError('No identifiable candidate direction')
    probes=probe_rows(name,candidates,tune_features,tune_labels,splits['selection'][2],'development_selection')
    shortlist=[]
    for method in ['difference_of_means','matched_difference','linear_probe']:
        choices=[c for c in candidates if c['method']==method and c['selection_ba'] is not None]
        if choices:shortlist.append(max(choices,key=lambda c:(c['selection_ba'],-c['loop'],-SITES.index(c['site']))))
    base_obj,base_ret=objective(tune_baseline,packs['selection']['g'])
    best=dict(shortlist[0],alpha=0.);best_score=base_obj
    zero_result=run(model,packs['selection'],best)[0]
    assert all(np.array_equal(zero_result[k],tune_baseline[k]) for k in tune_baseline)
    nonzero_trials=[]
    search=[dict(model=name,method='none',site='none',loop=None,alpha=0.,objective=base_obj,clean_retention12=base_ret,eligible=True)]
    for c in shortlist:
        for alpha in ALPHAS:
            trial=dict(c,alpha=alpha)
            result,_,_,_=run(model,packs['selection'],trial)
            obj,ret=objective(result,packs['selection']['g'])
            eligible=ret>=base_ret-.02-1e-10
            nonzero_trials.append((obj,ret,eligible,trial))
            search.append(dict(model=name,method=c['method'],site=c['site'],loop=c['loop'],alpha=alpha,objective=obj,clean_retention12=ret,eligible=eligible))
            if eligible and obj>best_score+1e-10:best=trial;best_score=obj
    policy_alpha=best['alpha']
    if policy_alpha==0:
        # Test a frozen nonzero diagnostic even when no intervention is recommended.
        pool=[t for t in nonzero_trials if t[2]] or nonzero_trials
        obj,ret,eligible,best=max(pool,key=lambda t:(t[0],-t[3]['alpha']))
        best_score=obj
    best=dict(best,policy_alpha=policy_alpha,development_beneficial=policy_alpha>0)
    dump(folder/'FROZEN_SELECTION.json',{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in best.items()} | dict(objective=best_score,baseline_objective=base_obj))
    csv_write(folder/'DEVELOPMENT_SEARCH.csv',search)
    torch.save({f'{c["method"]}/{c["site"]}/{c["loop"]}':torch.tensor(c['direction']) for c in candidates},folder/'candidate_directions.pt')
    # No evaluation forward pass occurs above the frozen selection write.
    data,ids,meta=splits['evaluation'];pack=prepare(model,take(data,ids,device),meta)
    baseline,features,labels,_=run(model,pack,capture=True)
    np.savez_compressed(folder/'held_out_activations.npz',
                        **{f'{s}/{l}':v for (s,l),v in features.items()},
                        **{f'labels/{l}':v for l,v in labels.items()})
    probes+=probe_rows(name,candidates,features,labels,meta,'held_out_evaluation')
    csv_write(folder/'PROBE_RESULTS.csv',probes)
    g=pack['g'];h=model.hidden
    x=fit_features[(best['site'],best['loop'])];y=fit_labels[best['loop']].reshape(4,-1)
    rng=np.random.default_rng(20261127)
    shuffled=y.copy()
    for i in range(y.shape[1]):shuffled[:,i]=rng.permutation(y[:,i])
    flat=shuffled.ravel();shuffled_direction=x[flat].mean(0)-x[~flat].mean(0)
    norm=np.linalg.norm(shuffled_direction)
    if norm<1e-9:raise RuntimeError('Degenerate shuffled-label control')
    shuffled_direction/=norm
    controls=[('no_steering',None),('positive',best),('negative',dict(best,alpha=-best['alpha']))]
    for k in range(3):
        vector=rng.normal(size=h);vector/=np.linalg.norm(vector)
        controls.append((f'random_{k}',dict(best,direction=vector)))
    controls.append(('shuffled_labels',dict(best,direction=shuffled_direction)))
    patch=np.tile(features[(best['site'],best['loop'])][:g],(4,1))
    controls.append(('matched_canonical_patch',dict(best,patch=patch)))
    rows=[];control_rows=[];arrays={};all_metrics={}
    for control,it in controls:
        metrics=baseline if it is None else run(model,pack,it)[0]
        all_metrics[control]=metrics
        if control=='positive' and best['alpha']==0:
            assert all(np.array_equal(metrics[k],baseline[k]) for k in baseline),'Zero intervention changed outputs'
        rows+=metric_rows(name,control,metrics,g,best,control=='matched_canonical_patch')
        for k,v in metrics.items():arrays[control+'/'+k]=v
        for label,indices in [('dirty',np.arange(2*g,4*g)),('clean',np.arange(0,2*g))]:
            # Average the two state conditions within a graph before bootstrapping.
            end=metrics['target_valid'][-1,indices].reshape(2,g).mean(0)
            base_end=baseline['target_valid'][-1,indices].reshape(2,g).mean(0)
            auc=metrics['target_valid'][1:,indices].reshape(8,2,g).mean((0,1))
            base_auc=baseline['target_valid'][1:,indices].reshape(8,2,g).mean((0,1))
            diff,low,high=paired_interval(end,base_end);da,la,ha=paired_interval(auc,base_auc)
            control_rows.append(dict(model=name,group=group,seed=42,n=128,control=control,subset=label,graphs=g,
                                     endpoint=float(end.mean()),baseline_endpoint=float(base_end.mean()),difference=diff,ci_low=low,ci_high=high,
                                     curve_mean=float(auc.mean()),curve_difference=da,curve_ci_low=la,curve_ci_high=ha,
                                     method=best['method'],site=best['site'],loop=best['loop'],alpha=best['alpha'],
                                     policy_alpha=best['policy_alpha'],development_beneficial=best['development_beneficial'],
                                     oracle_assisted=control=='matched_canonical_patch',
                                     vector_norm=1. if it is not None and 'patch' not in it else None,
                                     displacement_l2=abs(it['alpha'])*it['rms']*math.sqrt(h) if it is not None and 'patch' not in it else None))
    # Natural no-injection trajectory distinguishes intervention effects from ordinary recomputation.
    natural=pack['natural'];natural_md=metadata_for(pack['original'],meta)
    natural_curve=[state_metrics(natural,natural_md)]
    for _ in range(8):
        natural=model.feedback(*model.step(pack['original'],natural));natural_curve.append(state_metrics(natural,natural_md))
    arrays.update({'natural/'+k:np.stack([v[k] for v in natural_curve]) for k in natural_curve[0]})
    np.savez_compressed(folder/'per_graph_metrics.npz',**arrays)
    csv_write(folder/'STEERING_RESULTS.csv',rows);csv_write(folder/'STEERING_CONTROLS.csv',control_rows)
    after=digest_model(model)
    assert before==after,'Frozen weights changed'
    assert checkpoint.stat().st_size==file_stat.st_size and checkpoint.stat().st_mtime_ns==file_stat.st_mtime_ns
    audit=dict(model=name,checkpoint=str(checkpoint),weight_sha256_before=before,weight_sha256_after=after,
               checkpoint_unchanged=True,activation_shapes=shapes,hidden_loop5_pair_difference=hidden_difference,
               hidden_channel_active=group in 'CD',hooks_match_no_hooks=True,source_semantics='independent queue BFS',
               candidate_count=len(candidates),status='complete')
    dump(folder/'ACTIVATION_AUDIT.json',audit)
    (folder/'DONE').write_text('pilot complete; original model and files unchanged\n')
    del model,packs,pack;torch.cuda.empty_cache()
    print('MODEL_DONE',name,'alpha',best['alpha'],'method',best['method'],'site',best['site'],'loop',best['loop'],flush=True)
    return rows,control_rows,probes,search,audit


def draw_and_report(rows,controls,probes,searches,audits,status):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'savefig.dpi':180})
    csv_write(OUT/'STEERING_RESULTS.csv',rows);csv_write(OUT/'STEERING_CONTROLS.csv',controls)
    csv_write(OUT/'STEERING_PROBES.csv',probes);csv_write(OUT/'STEERING_DEVELOPMENT_SEARCH.csv',searches)
    groups=[g for g in 'DABC' if any(r['group']==g for r in rows)]
    if groups:
        fig,axes=plt.subplots(2,len(groups),figsize=(4*len(groups),7),squeeze=False,sharey=True)
        for j,g in enumerate(groups):
            for i,(subset,conds) in enumerate([('Dirty recovery',['invalid','pending']),('Clean retention',['canonical','alternative'])]):
                for control in ['no_steering','positive','negative','random_0','shuffled_labels','matched_canonical_patch']:
                    ys=[]
                    for loop in range(4,13):
                        a=[r['target_valid_count']/r['graphs'] for r in rows if r['group']==g and r['control']==control and r['condition'] in conds and r['loop']==loop]
                        ys.append(np.mean(a) if a else np.nan)
                    axes[i,j].plot(range(4,13),ys,label=control,linewidth=1.5)
                axes[i,j].set(title=f'4L384 {g}, seed42 — {subset}',xlabel='Absolute loop',ylim=(-.03,1.03));axes[i,j].grid(alpha=.2)
        axes[0,0].set_ylabel('Target semantic validity');axes[1,0].set_ylabel('Target semantic validity')
        axes[0,-1].legend(fontsize=7)
        fig.suptitle('Held-out n=128 pilot; identical target schedule; patching is oracle-assisted')
        fig.tight_layout();fig.savefig(OUT/'STEERING_RECOVERY_RETENTION.png');plt.close(fig)
        fig,axes=plt.subplots(1,len(groups),figsize=(4*len(groups),5),squeeze=False)
        for j,g in enumerate(groups):
            a=np.full((len(SITES),2),np.nan)
            for si,site in enumerate(SITES):
                for li,loop in enumerate((5,6)):
                    p=[r for r in probes if r['group']==g and r['split']=='development_selection' and r['stratum']=='all' and r['method']=='linear_probe' and r['site']==site and r['loop']==loop]
                    if p and p[0]['balanced_accuracy'] is not None:a[si,li]=p[0]['balanced_accuracy']
            im=axes[0,j].imshow(a,vmin=0,vmax=1,cmap='viridis',aspect='auto')
            axes[0,j].set_xticks([0,1],['Loop5','Loop6']);axes[0,j].set_yticks(range(len(SITES)),SITES)
            axes[0,j].set_title(f'{g}: development probe BA')
            for si in range(len(SITES)):
                for li in range(2):axes[0,j].text(li,si,'NA' if np.isnan(a[si,li]) else f'{a[si,li]:.2f}',ha='center',va='center',color='white')
        fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.7,label='Balanced accuracy (not causal effect)')
        fig.suptitle('Layer × loop audit; A/B hidden absent; hidden Loop5 excluded')
        fig.savefig(OUT/'STEERING_LAYER_LOOP_HEATMAP.png',bbox_inches='tight');plt.close(fig)
    lines=['# BFS Steering Pilot 实验报告','',f'状态：{status}。完成模型：{len(groups)}/4；预定 4L384 A/B/C/D，seed42。没有扩展到24个模型。','',
           '开发拟合64图、开发选择32图、冻结正式评价128图，n=128。全部图/目标配对且图不跨划分重复。仅干预指定目标，四种状态使用相同时间和强度，不按真实错误标签开关干预。',
           '所有权重冻结。实际注入在 Loop4 后；计算 Loop5 才首先受影响。C/D 的 Loop5 输入 hidden 完全相同，hidden 方向只在 Loop6 考察。A/B 无该干预通道。',
           '', '## 正式评价结果','',
           '|模型|状态|对照|Loop12有效率|相对无干预差值|配对图95%区间|曲线平均差|alpha|位置|',
           '|---|---|---|---:|---:|---|---:|---:|---|']
    for r in controls:
        lines.append(f"|{r['model']}|{r['subset']}|{r['control']}|{100*r['endpoint']:.2f}%|{100*r['difference']:+.2f}pp|[{100*r['ci_low']:.2f}, {100*r['ci_high']:.2f}]|{100*r['curve_difference']:+.2f}pp|{r['alpha']}|{r['site']}@{r['loop']}|")
    lines += ['', '## 可预测性与因果作用','',
      'STEERING_PROBES.csv 保存全部可识别的层/循环/方向，包括开发与正式 held-out balanced accuracy、替代合法 parent 对照、排除 Pending 的对照和深度分层。层循环热图展示开发集线性 probe 的 balanced accuracy，不是逐层因果效果热图。',
      '开发集按预先规定的目标选择方向/层/循环/强度；FROZEN_SELECTION.json 在任何评价 forward 前写出。policy_alpha=0 表示开发集没有找到符合干净状态保护约束的收益。此时仍以开发集最佳非零配置进行有符号机制诊断，不能把该诊断配置称为推荐策略或成功 steering。',
      '正负、等范数随机（三次）、打乱标签和 activation patching 的结果全部保留。随机方向方差、干净状态破坏以及替代合法 parent 的保留需要与恢复收益一起判断。Patching 使用同图 canonical 激活，是 oracle-assisted 对照。',
      '', '## 五个研究问题的证据范围','',
      '1. 是否可预测：以独立图的 probe balanced accuracy 及 alternative-vs-invalid/without-pending 子集衡量；不能用训练集分离率回答。',
      '2. 是否因果：以正式评价的有符号干预相对无干预和随机/打乱方向的配对差衡量；若只提高 probe accuracy 或仅 patching 有效，均不足以认定部署型纠错方向。',
      '3. 是否恢复且保持：dirty 与 clean 的曲线和差值同时报告，另列 Valid→Invalid、Invalid→Valid、整图 FS、parent chain 及 alternative parent 保留。没有用总体准确率隐藏回退。',
      '4. 是否共享路径：四个模型逐个列出位置与效应；跨独立模型坐标不对齐，没有用裸向量余弦宣称共享方向。单个训练 seed、单个容量/规模不足以证明泛化。',
      '5. 替代解释：自然无注入轨迹保存在 per_graph_metrics.npz；已有错误会被普通重算修复。one-hot 目标构造也可能使连续模型发生分布偏移，方向可能只是复制状态字段/置信度或 canonical 偏好。',
      '', '## 限制与扩展决定','',
      '“干净”指目标被设为语义合法，整张图其他节点保留自然状态。Pending 是合成未访问状态，不是已验证的完整合法 BFS 前缀。固定 n=128 并在同一图同一目标内配对控制图规模/深度，但尚未测跨规模、其他深度分布或训练 seed 泛化。',
      '暂不自动扩展24个模型。先审阅收益是否超过随机/打乱对照、是否保留合法替代 parent，及其配对区间；再决定增加seed/规模。即使方向可预测且有效，也不宣称已经发现主动错误检测机制。',
      '', '## 可复核文件','',
      '每模型保留 FROZEN_SELECTION.json、candidate_directions.pt、ACTIVATION_AUDIT.json、PROBE_RESULTS.csv、DEVELOPMENT_SEARCH.csv、per_graph_metrics.npz、全部控制表。审计包含权重前后SHA256、激活真实形状、零干预一致性与 hidden 时序检查。']
    (OUT/'STEERING_PILOT_REPORT.md').write_text('\n'.join(lines)+'\n')
    dump(OUT/'STEERING_STATUS.json',dict(status=status,completed_models=groups,audits=audits))


def main():
    OUT.mkdir(exist_ok=True)
    audit=json.loads((OUT/'RECOVERY_AUDIT.json').read_text())['summary']
    assert audit['parsed_files']==72 and not audit['errors'] and (OUT/'RECOVERY_FINAL_SUMMARY.md').exists()
    torch.set_num_threads(2);torch.set_float32_matmul_precision('medium');torch.manual_seed(20261127)
    np.random.seed(20261127)
    verifier_self_test()
    device=choose_device()
    # Load metadata from a checkpoint; no evaluation predictions are used to define splits.
    saved=torch.load(EXP/'runs/4L384_D_seed42/last.pt',map_location='cpu',weights_only=False)
    cfg=saved['config'];del saved
    validation=load_fixed(cfg['data']['validation']);test=load_fixed(cfg['data']['test'][128])
    used=set();fit,fm=make_split(validation,64,used);tune,tm=make_split(validation,32,used);evaluation,em=make_split(test,128,used)
    manifest=dict(protocol='STEERING_PROTOCOL.md',capacity='4L384',seeds=[42],n=128,groups=['D','A','B','C'],
                  fit=fm,selection=tm,evaluation=em,unique_graphs=len(used),alpha_grid=[0.]+ALPHAS,
                  injection_loop=4,candidate_computation_loops=[5,6],post_loops=8,
                  validation_sha256=cfg['data']['validation']['sha256'],test_sha256=cfg['data']['test'][128]['sha256'])
    dump(OUT/'STEERING_SPLIT_MANIFEST.json',manifest)
    splits={'fit':(validation,fit,fm),'selection':(validation,tune,tm),'evaluation':(test,evaluation,em)}
    rows=[];controls=[];probes=[];searches=[];audits=[]
    for group in 'DABC':
        result=one_model(group,device,splits,manifest)
        for target,items in zip([rows,controls,probes,searches],result[:4]):target.extend(items)
        audits.append(result[4])
        draw_and_report(rows,controls,probes,searches,audits,'complete' if group=='C' else 'partial')
    print('PILOT_COMPLETE',flush=True)


if __name__=='__main__':
    try:main()
    except Exception:
        detail=traceback.format_exc()
        print(detail,flush=True)
        (OUT/'STEERING_FAILURE.txt').write_text(detail)
        if not (OUT/'STEERING_PILOT_REPORT.md').exists():
            (OUT/'STEERING_PILOT_REPORT.md').write_text('# Steering Pilot 尚未完成\n\n实际执行失败，未生成科学结论。已完成结果保留。\n\n```\n'+detail+'\n```\n')
        raise
