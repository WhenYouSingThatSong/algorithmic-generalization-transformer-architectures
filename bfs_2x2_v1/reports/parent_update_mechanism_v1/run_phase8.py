import sys,argparse,json,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from phase8_runtime import *
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,brier_score_loss

def atomic_npz(path,**arrays):
    tmp=path.with_name(path.stem+'.tmp.npz');np.savez_compressed(tmp,**arrays);tmp.replace(path)
def catdict(rows):return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}

@torch.no_grad()
def prepare(m,d):
    histories=[];donors={c:[] for c in CONDITIONS[:4]};donor_parent={c:[] for c in CONDITIONS[:4]}
    for first in range(0,len(d['target']),16):
        ids=np.arange(first,min(first+16,len(d['target'])));b=batch(d,ids);hist=natural(m,b);histories.append(hist)
        for c in donors:
            ds=m.feedback(*m.step(b,inject(hist[3],d,ids,c)));donors[c].append(ds[2][torch.arange(len(ids)),torch.tensor(d['target'][ids])]);donor_parent[c].append(ds[0].argmax(-1)[torch.arange(len(ids)),torch.tensor(d['target'][ids])].numpy())
    states=[tuple(torch.cat([h[l][j] for h in histories]) for j in range(3)) for l in [3,4]]
    return states,{c:torch.cat(a) for c,a in donors.items()},{c:np.concatenate(a) for c,a in donor_parent.items()}

@torch.no_grad()
def validate(m,d,prepared):
    ids=np.arange(2);b=batch(d,ids);state=tuple(x[:2] for x in prepared[0][1]);plain=m.step(b,state);hook=PathHooks(m,d['target'][:2]);hook.loop=5;out=m.step(b,state);hook.close();diff=max(float((a-b).abs().max()) for a,b in zip(plain,out));assert diff<1e-5
    pp=[];aa=[]
    for c in CONDITIONS[:4]:
        st=inject(state,d,ids,c);h=PathHooks(m,d['target'][:2],'all_parent_off');h.loop=5;pp.append(m.step(b,st)[0]);h.close()
        h=PathHooks(m,d['target'][:2],'available_feedback_off');h.loop=5;aa.append(m.step(b,st)[0]);h.close()
    dp=max(float((x-pp[0]).abs().max()) for x in pp);da=max(float((x-aa[0]).abs().max()) for x in aa);assert dp<1e-5 and da<1e-5
    return dict(hook_max_abs=diff,all_parent_independence_max_abs=dp,available_feedback_independence_max_abs=da,static_graph_unchanged=True)

@torch.no_grad()
def collect_baselines(m,d,prepared,keep):
    state4=prepared[0][1];rows=[];allfeatures=[];alllabels=[];allids=[];allconditions=[]
    for ci,c in enumerate(['natural']+CONDITIONS[:4]):
        parts=[]
        for first in range(0,len(d['target']),16):
            ids=np.arange(first,min(first+16,len(d['target'])));st=tuple(x[ids] for x in state4)
            if c!='natural':st=inject(st,d,ids,c)
            r=rollout(m,batch(d,ids),st,d,ids,collect=True)
            # Training samples are selected independently of correctness, fixed across loops/conditions.
            indices=[]
            for i in ids:
                rng=np.random.default_rng(810000+len(d['distance'][i])*1000+int(i));nodes=rng.choice(len(d['distance'][i]),16,replace=False);nodes[0]=d['target'][i];indices.append(np.unique(nodes))
            for j,i in enumerate(ids):
                nodes=indices[j];allfeatures.append(r['features'][j][:,nodes].reshape(-1,16));alllabels.append(r['labels'][j][:,nodes].reshape(-1));allids.append(np.full(8*len(nodes),i));allconditions.append(np.full(8*len(nodes),ci))
            if keep:parts.append(r)
        if keep:rows.append(catdict(parts))
    samples=dict(x=np.concatenate(allfeatures),y=np.concatenate(alllabels),graph_index=np.concatenate(allids),condition=np.concatenate(allconditions))
    return ({k:np.stack([r[k] for r in rows]) for k in rows[0]} if keep else None),samples

def train_gate(fit,pilot):
    scaler=StandardScaler();x=scaler.fit_transform(fit['x']);model=LogisticRegression(C=1.,class_weight='balanced',solver='liblinear',max_iter=1000,random_state=42).fit(x,fit['y'])
    score=model.predict_proba(scaler.transform(pilot['x']))[:,1];invalid=~pilot['y'];valid=pilot['y'];choices=[]
    for threshold in [.5,.75,.9,.95,.99,1.01]:
        false=int(((score>=threshold)&invalid).sum());den=int(invalid.sum());choices.append(dict(threshold=threshold,false_cache=false,invalid_denominator=den,false_cache_rate=false/den if den else None,valid_cache=int(((score>=threshold)&valid).sum()),valid_denominator=int(valid.sum())))
    feasible=[r for r in choices if r['invalid_denominator']>0 and r['false_cache_rate']<=.01];selected=feasible[0]['threshold'] if feasible else 1.01
    return dict(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coef=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),threshold=selected,choices=choices,fit_rows=len(fit['y']),fit_positive=int(fit['y'].sum()),development_rows=len(pilot['y']),development_auc=float(roc_auc_score(pilot['y'],score)),development_brier=float(brier_score_loss(pilot['y'],score)))

@torch.no_grad()
def experiment_ab(m,d,prepared,seed):
    state4=prepared[0][1];h=prepared[1];donorpar=prepared[2];g=len(d['target']);idx=torch.arange(g);t=torch.tensor(d['target']);n=d['adj'].shape[-1];rng=np.random.default_rng(802800+seed+n);cases=[];states=[]
    normal=clone(state4);normal[1][idx,t]=1
    for c in CONDITIONS:
        key=c if c in CONDITIONS[:4] else 'alternative';pc=inject(normal,d,np.arange(g),c);hc=h[key];h0=normal[2][idx,t];delta=hc-h0;noise=rng.normal(size=hc.shape);noise*=delta.norm(dim=-1).numpy()[:,None]/np.linalg.norm(noise,axis=1,keepdims=True)
        methods=['parent_only','hidden_only','matched_parent_hidden','parent_read_off','edge_parent_off','all_parent_off','available_feedback_off']
        if c in CONDITIONS[:4]:methods+=['hidden_shuffled','hidden_equal_norm_random']
        if c in ['canonical','counterfactual','placebo']:methods+=['normal_feedback']
        if c=='canonical':methods+=['hidden_identity_sham']
        for method in methods:
            st=clone(normal if method in ['hidden_only','normal_feedback','hidden_identity_sham'] else pc)
            if method in ['hidden_only','matched_parent_hidden']:st[2][idx,t]=hc
            elif method=='hidden_shuffled':st[2][idx,t]=torch.roll(hc,1,0)
            elif method=='hidden_equal_norm_random':st[2][idx,t]=h0+torch.tensor(noise,dtype=h0.dtype)
            path=method if method.endswith('_off') else 'normal'
            cases.append(dict(condition=c,method=method,path=path,adjkey=c if c in ['counterfactual','placebo'] else 'adj',donor=key));states.append(st)
    results=[[] for _ in cases];source_ids=[[] for _ in cases]
    # Batch independent cases that share a hook path; preserves per-case graph identities.
    for path in sorted({c['path'] for c in cases}):
        entries=[(ci,j) for ci,c in enumerate(cases) if c['path']==path for j in range(g)]
        for first in range(0,len(entries),16):
            es=entries[first:first+16];ids=np.array([j for ci,j in es]);bb=batch(d,ids);bb['adj']=torch.tensor(np.stack([d[cases[ci]['adjkey']][j] for ci,j in es]),dtype=torch.float32);st=tuple(torch.stack([states[ci][k][j] for ci,j in es]) for k in range(3));r=rollout(m,bb,st,d,ids,path=path)
            for ci in set(ci for ci,j in es):
                subset=np.array([kk for kk,(cc,j) in enumerate(es) if cc==ci]);results[ci].append({k:v[subset] for k,v in r.items()});source_ids[ci].extend([es[k][1] for k in subset])
    merged=[]
    for ci,parts in enumerate(results):
        rr=catdict(parts);order=np.argsort(source_ids[ci]);rr={k:v[order] for k,v in rr.items()};st=states[ci];rr['parent_perturb_norm']=(st[0][idx,t]-normal[0][idx,t]).norm(dim=-1).numpy();rr['hidden_perturb_norm']=(st[2][idx,t]-normal[2][idx,t]).norm(dim=-1).numpy();rr['donor_parent4']=donorpar[cases[ci]['donor']];merged.append(rr)
    return dict(**{k:np.stack([r[k] for r in merged]) for k in merged[0]},metadata=np.array(json.dumps(cases)),graph_index=np.arange(g),target=d['target'])

@torch.no_grad()
def offline_readout(base,ci,d,gate,policy,scope):
    g=len(d['target']);b=batch(d,np.arange(g));p=torch.tensor(base['probabilities'][ci,:,0]);r=torch.tensor(base['reach_probabilities'][ci,:,0]);h=torch.zeros(g,p.shape[1],1);st=(p,r,h);prev=p.argmax(-1);t=d['target'];ms=[metrics(st,b,d['distance'],t)];cached=[];scores=[];margins=[]
    for k in range(8):
        cur=ms[-1];f=gate_features(st,prev,b,k+5)
        if policy=='cache':cache=np.ones_like(cur['node_parent_valid']);score=cache.astype(float)
        elif policy=='oracle':cache=cur['node_parent_valid'];score=cache.astype(float)
        else:score=gate_probability(gate,f);cache=score>=gate['threshold']
        if scope=='graph':cache=np.repeat(cache.all(1)[:,None],cache.shape[1],1)
        cached.append(cache);scores.append(score);log=base['parent_logits'][ci,:,k];old=cur['target_parent'];other=log.copy();other[np.arange(g),old]=-np.inf;margins.append(log[np.arange(g),old]-other.max(1))
        prev=st[0].argmax(-1);p=torch.where(torch.tensor(cache)[:,:,None],st[0],torch.tensor(base['probabilities'][ci,:,k+1]));r=torch.tensor(base['reach_probabilities'][ci,:,k+1]);st=(p,r,h);ms.append(metrics(st,b,d['distance'],t))
    rr={k:np.stack([x[k] for x in ms],1) for k in ms[0]};rr.update(parent_logits=base['parent_logits'][ci],old_parent_margin=np.stack(margins,1),cache_mask=np.stack(cached,1),gate_probability=np.stack(scores,1));return rr

@torch.no_grad()
def experiment_c(m,d,prepared,base,gate):
    cases=[];results=[];g=len(d['target']);keys=['node_valid','node_parent_valid','target_valid','target_parent_valid','target_chain','graph_fs','parent','target_parent','reach','parent_logits','old_parent_margin','cache_mask','gate_probability']
    for ci,c in enumerate(['natural']+CONDITIONS[:4]):
        cases.append(dict(condition=c,policy='update',scope='all',mode='normal',oracle=False));results.append({k:base[k][ci] for k in keys})
        for mode in ['readout','feedback']:
            for scope in ['node','graph']:
                for policy in ['cache','oracle','learned']:
                    if mode=='readout':r=offline_readout(base,ci,d,gate,policy,scope)
                    else:
                        parts=[]
                        for first in range(0,g,16):
                            ids=np.arange(first,min(first+16,g));st=tuple(x[ids] for x in prepared[0][1])
                            if c!='natural':st=inject(st,d,ids,c)
                            parts.append(rollout(m,batch(d,ids),st,d,ids,gate=gate,policy=policy,scope=scope))
                        r=catdict(parts)
                    cases.append(dict(condition=c,policy=policy,scope=scope,mode=mode,oracle=policy=='oracle'));results.append(r)
    return dict(**{k:np.stack([r[k] for r in results]) for k in keys},metadata=np.array(json.dumps(cases)),graph_index=np.arange(g),target=d['target'])

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);ap.add_argument('--stage',choices=['pilot','evaluation'],required=True);args=ap.parse_args();(ROOT/'raw').mkdir(exist_ok=True);(ROOT/'gates').mkdir(exist_ok=True)
    if args.stage=='evaluation':assert (ROOT/'PROTOCOL_FREEZE.json').exists()
    for group in ['C','D']:
        m,config,info=load_model(group,args.seed)
        for n in [32,128]:
            name=f'{group}_{args.seed}_n{n}';done=ROOT/'raw'/f'{name}_{args.stage}_DONE.json'
            if done.exists():continue
            start=time.monotonic();d=data(n,args.stage);prep=prepare(m,d);validation=validate(m,d,prep)
            (ROOT/'raw'/f'{name}_MODEL.json').write_text(json.dumps(dict(config=config,checkpoint=info,validation=validation),indent=2))
            bp=ROOT/'raw'/f'{name}_{args.stage}_baseline.npz'
            if bp.exists():
                with np.load(bp) as z:base={k:z[k] for k in z.files}
                with np.load(ROOT/'raw'/f'{name}_{args.stage}_samples.npz') as z:samples={k:z[k] for k in z.files}
            else:
                base,samples=collect_baselines(m,d,prep,True);atomic_npz(bp,**base);atomic_npz(ROOT/'raw'/f'{name}_{args.stage}_samples.npz',**samples)
            print('BASELINE_DONE',name,args.stage,round(time.monotonic()-start,1),flush=True)
            gp=ROOT/'gates'/f'{name}.json'
            if args.stage=='pilot':
                fp=ROOT/'raw'/f'{name}_fit_samples.npz'
                if fp.exists():
                    with np.load(fp) as z:fit={k:z[k] for k in z.files}
                else:
                    fd=data(n,'fit');_,fit=collect_baselines(m,fd,prepare(m,fd),False);atomic_npz(fp,**fit)
                gate=train_gate(fit,samples);gp.write_text(json.dumps(gate,indent=2))
            else:gate=json.loads(gp.read_text())
            print('GATE_READY',name,'threshold',gate['threshold'],flush=True)
            apath=ROOT/'raw'/f'{name}_{args.stage}_AB.npz'
            if not apath.exists():atomic_npz(apath,**experiment_ab(m,d,prep,args.seed))
            print('AB_DONE',name,args.stage,round(time.monotonic()-start,1),flush=True)
            cp=ROOT/'raw'/f'{name}_{args.stage}_C.npz'
            if not cp.exists():atomic_npz(cp,**experiment_c(m,d,prep,base,gate))
            assert digest(m)==info['weights_sha256'];done.write_text(json.dumps(dict(weights_unchanged=True,weights_sha256=digest(m),graphs=len(d['target']),seconds=time.monotonic()-start,validation=validation),indent=2));print('COHORT_DONE',name,args.stage,round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':main()
