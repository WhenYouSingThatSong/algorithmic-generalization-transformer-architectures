"""Resumable CPU frozen-model diagnostic inference. All outputs are independent."""
import sys,os,json,time,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from causal_runtime import *
CONDITIONS=['canonical','alternative','invalid_distance','invalid_nonedge','pending','counterfactual','placebo']
SITES=['parent_read','hidden_feedback','layer_0','layer_1','layer_2','layer_3','z','layer_1_attention']

def dataset(n,split):
    with np.load(ROOT/'data'/f'n{n}_{split}.npz') as z:return {k:z[k] for k in z.files}

def natural(m,b,steps=4):
    states=[clone(m.initial(b))];outputs=[]
    for _ in range(steps):
        out=m.step(b,states[-1]);outputs.append(out);states.append(clone(m.feedback(*out)))
    return states,outputs

def inject(state,d,ids,cond):
    p,r,h=clone(state);t=d['target'][ids];idx=torch.arange(len(ids));n=p.shape[-1]
    k=d['canonical'][ids,t] if cond=='canonical' else d['alternative'][ids] if cond in ['alternative','counterfactual','placebo','pending'] else d[cond][ids]
    p[idx,t]=.1/(n-1);p[idx,t,torch.tensor(k,dtype=torch.long)]=.9;r[idx,t]=0. if cond=='pending' else 1.
    return p,r,h

def features(state,previous,b,d,ids,original,loop):
    p,r,h=state;g,n=r.shape;ix=torch.arange(g);t=torch.tensor(d['target'][ids]);row=p[ix,t];v,k=row.topk(2);pid=k[:,0];dist=d['distance'][ids];a=b['adj'];deg=a.sum(-1)
    f=torch.stack([pid/n,t/n,torch.tensor(d['source'][ids])/n,r[ix,t],deg[ix,t]/n,deg[ix,pid]/n,torch.tensor(dist[np.arange(g),t]),row[ix,t],v[:,0],-(row*row.clamp_min(1e-12).log()).sum(-1),v[:,0]-v[:,1],(pid!=previous[0].argmax(-1)[ix,t]).float(),torch.full((g,),loop/12),torch.full((g,),n/128),(row-original[0][ix,t]).norm(dim=-1)],1)
    oracle=np.stack([a[ix,t,pid].numpy(),dist[np.arange(g),pid],dist[np.arange(g),t]],1)
    return f.numpy(),oracle

@torch.no_grad()
def representation(m,group,seed,n,split):
    path=ROOT/'raw'/f'{group}_{seed}_n{n}_{split}.npz'
    if path.exists():return
    d=dataset(n,split);pieces=[];start=time.monotonic()
    for first in range(0,len(d['target']),4):
        ids=np.arange(first,min(first+4,len(d['target'])));b0=batch(d,ids);hist,outs=natural(m,b0)
        for ci,cond in enumerate(CONDITIONS):
            b=batch(d,ids,cond if cond in ['counterfactual','placebo'] else 'adj');state=inject(hist[4],d,ids,cond);t=d['target'][ids]
            hook=Hooks(m,t);measures=[measure(state,b,d['distance'][ids],t)];fs=[];ors=[];logits=[];prev=hist[3]
            for loop in range(5,13):
                if loop in [5,6]:
                    f,o=features(state,prev,b,d,ids,hist[4],loop);fs.append(f);ors.append(o)
                hook.loop=loop;out=m.step(b,state);prev=state;state=m.feedback(*out)
                logits.append(out[0][torch.arange(len(ids)),torch.tensor(t)].numpy().copy())
                measures.append(measure(state,b,d['distance'][ids],t))
            hook.close()
            item=dict(graph_index=ids,condition=np.full(len(ids),ci),features=np.stack(fs,1),oracle_features=np.stack(ors,1),activations=np.stack([np.stack([hook.saved[s,l] for s in SITES],1) for l in [5,6]],1),parent_logits=np.stack(logits,1),natural_parent4=hist[4][0].argmax(-1).numpy(),natural_reach4=(hist[4][1]>.5).numpy(),natural_valid4=measure(hist[4],b0,d['distance'][ids],t)['node_valid'])
            for k in measures[0]:item[k]=np.stack([a[k] for a in measures],1)
            pieces.append(item)
        if first%32==0:print('REP_PROGRESS',group,seed,n,split,first,round(time.monotonic()-start,1),flush=True)
    arrays={k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]};arrays['sites']=np.array(SITES);arrays['conditions']=np.array(CONDITIONS)
    np.savez_compressed(path,**arrays);print('REP_DONE',path.name,round(time.monotonic()-start,1),flush=True)

@torch.no_grad()
def validate(m,group,seed):
    tests=[]
    for n in [32,128]:
        d=dataset(n,'fit');b=batch(d,[0,1]);hist,_=natural(m,b);state=hist[4];plain=m.step(b,state);h=Hooks(m,d['target'][:2]);h.loop=5;out=m.step(b,state);h.close()
        diff=max(float((x-y).abs().max()) for x,y in zip(plain,out));assert diff<1e-5
        hh=Hooks(m,d['target'][:2],False,[dict(site='layer_1',loop=5,mode='patch',value=h.saved['layer_1',5])]);hh.loop=5;out=m.step(b,state);hh.close();identity=max(float((x-y).abs().max()) for x,y in zip(plain,out));assert identity<1e-5
        if group in 'AB':assert 'hidden_feedback' not in h.shapes and not bool(state[2].any())
        tests.append(dict(n=n,no_intervention_max_abs=diff,identity_patch_max_abs=identity,shapes=h.shapes,hidden_feedback_active='hidden_feedback' in h.shapes))
    return dict(group=group,seed=seed,tests=tests)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',default='representation');ap.add_argument('--group');ap.add_argument('--seed',type=int);args=ap.parse_args()
    (ROOT/'raw').mkdir(exist_ok=True);(ROOT/'logs').mkdir(exist_ok=True)
    if args.stage=='causal' and args.group is None:
        controls=[]
        for control in 'AB':
            cm,cc,ci=load_model(control,42);controls.append(dict(checkpoint=ci,validation=validate(cm,control,42)));assert digest(cm)==ci['weights_sha256']
        (ROOT/'raw'/'AB_HOOK_VALIDATION.json').write_text(json.dumps(controls,indent=2))
    for group in ([args.group] if args.group else ['C','D']):
        for seed in ([args.seed] if args.seed else [42,1234,2025]):
            m,c,info=load_model(group,seed);v=validate(m,group,seed)
            (ROOT/'raw'/f'{group}_{seed}_MODEL.json').write_text(json.dumps(dict(config=c,checkpoint=info,validation=v),indent=2))
            if args.stage=='representation':
                for n in [32,128]:
                    for split in ['fit','development','evaluation']:representation(m,group,seed,n,split)
            elif args.stage=='causal':
                from run_causal import causal_pilot
                for n in [32,128]:causal_pilot(m,group,seed,n)
            assert digest(m)==info['weights_sha256']
            (ROOT/'raw'/f'{group}_{seed}_{args.stage}_DONE.json').write_text(json.dumps(dict(weights_unchanged=True,weights_sha256=digest(m),time=time.time())))
            print('MODEL_DONE',group,seed,args.stage,flush=True)
if __name__=='__main__':main()
