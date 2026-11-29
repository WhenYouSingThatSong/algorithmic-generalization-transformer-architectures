import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import json,warnings,hashlib,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,RidgeClassifier
from sklearn.metrics import roc_auc_score,average_precision_score,balanced_accuracy_score,brier_score_loss
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
TARGETS=['current_parent_valid','next_parent_change','next_semantic_improvement','recovered_by12','regressed_by12']

def read(p):
    with np.load(p) as z:d={k:z[k] for k in z.files}
    if 'features' in d:
        # Exactly matched injection confidence must not leak Parent index through
        # float32 reduction-order differences magnified by standardization.
        n=d['parent_logits'].shape[-1];d['features'][:,0,8]=.9;d['features'][:,0,9]=-.9*np.log(.9)-.1*np.log(.1/(n-1));d['features'][:,0,10]=.9-.1/(n-1)
        prior=p.with_name(p.stem+'_prior.npz')
        if prior.exists():
            with np.load(prior) as z:d['features'][:,0,11]=z['previous_model_parent_change'][d['graph_index']]
    return d
def labels(d,li,target):
    now=d['target_valid'][:,li];future=d['target_valid'][:,li+1:];mask=d['condition']!=4
    if target=='current_parent_valid':y=d['target_parent_valid'][:,li]
    elif target=='next_parent_change':y=d['target_parent'][:,li]!=d['target_parent'][:,li+1]
    elif target=='next_semantic_improvement':y=~now&future[:,0]
    elif target=='recovered_by12':y=future.any(1);mask&=~now
    elif target=='regressed_by12':y=(~future).any(1);mask&=now
    return y.astype(int),mask
def metrics(y,p):
    if len(y)==0:return dict(auroc=np.nan,auprc=np.nan,balanced_accuracy=np.nan,brier=np.nan,ece=np.nan,count=0,positive=0)
    two=len(np.unique(y))==2
    ece=0.
    for a,b in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]):
        s=(p>=a)&(p<(b if b<1 else 1.00001))
        if s.any():ece+=s.mean()*abs(y[s].mean()-p[s].mean())
    return dict(auroc=roc_auc_score(y,p) if two else np.nan,auprc=average_precision_score(y,p) if two else np.nan,balanced_accuracy=balanced_accuracy_score(y,p>=.5) if two else np.nan,brier=brier_score_loss(y,p),ece=ece,count=len(y),positive=int(y.sum()))
def fit_predict(x,y,xx,method):
    if len(np.unique(y))<2:return [np.full(len(a),y.mean() if len(y) else .5) for a in xx],None
    scale=StandardScaler();x=scale.fit_transform(x);xx=[scale.transform(a) for a in xx]
    if method=='logistic':
        model=LogisticRegression(C=1.,solver='liblinear',max_iter=1000,random_state=42).fit(x,y)
        predict=lambda a:model.predict_proba(a)[:,1]
    elif method=='ridge':
        model=RidgeClassifier(alpha=1.).fit(x,y);predict=lambda a:expit(model.decision_function(a))
    else:
        direction=x[y==1].mean(0)-x[y==0].mean(0);mid=(x[y==1].mean(0)+x[y==0].mean(0))/2
        denom=np.std(x@direction)+1e-8;predict=lambda a:expit((a-mid)@direction/denom)
    return [predict(a) for a in xx],(scale,predict)

def cohort(group,seed,n):
    out=ROOT/'probe_parts'/f'{group}_{seed}_n{n}.csv'
    meta=out.with_suffix('.meta.json')
    if out.exists() and meta.exists() and json.loads(meta.read_text()).get('analysis_version')=='v2_true_previous_change':return
    paths=[ROOT/'raw'/f'{group}_{seed}_n{n}_{s}.npz' for s in ['fit','development','evaluation']]
    if not all(p.exists() for p in paths):return
    priors=[p.with_name(p.stem+'_prior.npz') for p in paths]
    if not all(p.exists() for p in priors):return
    if out.exists():
        (ROOT/'preliminary').mkdir(exist_ok=True)
        for old in [out,out.with_suffix('.npz')]:
            if old.exists():shutil.move(str(old),str(ROOT/'preliminary'/(old.stem+'_pre_v2'+old.suffix)))
    ds=[read(p) for p in paths];rows=[];predictions={};artifacts={}
    for li in [0,1]:
        features=[d['features'][:,li] for d in ds];inputs=[f[:,[0,1,2,3,4,5,6,7,14]] for f in features]
        for target in TARGETS:
            ys,ms=zip(*(labels(d,li,target) for d in ds));y=ys[0][ms[0]]
            specs=[('majority','constant',None),('input','logistic',inputs),('confidence','logistic',[f[:,8:11] for f in features]),('previous_change','logistic',[f[:,11:12] for f in features]),('baseline_all','logistic',features)]
            for si,site in enumerate(ds[0]['sites']):
                acts=[d['activations'][:,li,si] for d in ds]
                specs.extend([(str(site),method,acts) for method in ['logistic','ridge','difference_of_means']])
                specs.append((str(site)+'+baseline','logistic',[np.concatenate([f,a],1) for f,a in zip(features,acts)]))
            for feature,method,x in specs:
                if x is None:ps=[np.full(len(d['condition']),y.mean() if len(y) else .5) for d in ds[1:]];fitted=None
                else:ps,fitted=fit_predict(x[0][ms[0]],y,x[1:],method)
                for di,p in enumerate(ps,1):
                    d=ds[di];predictions[f'{li}|{target}|{feature}|{method}|{di}']=p.astype(np.float32)
                    for subset,submask in [('all_nonpending',np.ones(len(p),bool)),('same_graph',d['condition']<4),('identity_fixed_graph_edit',np.isin(d['condition'],[1,5,6]))]:
                        mask=ms[di]&submask
                        rows.append(dict(group=group,seed=seed,n=n,loop=li+5,target=target,feature=feature,method=method,split=['fit','development','evaluation'][di],subset=subset,fit_count=int(ms[0].sum()),fit_positive=int(y.sum()),source=paths[di].name,**metrics(ys[di][mask],p[mask])))
                    if target=='current_parent_valid':
                        mask=ms[di]&(d['condition']==1)
                        rows.append(dict(group=group,seed=seed,n=n,loop=li+5,target=target,feature=feature,method=method,split=['fit','development','evaluation'][di],subset='alternative_valid',fit_count=int(ms[0].sum()),fit_positive=int(y.sum()),source=paths[di].name,**metrics(ys[di][mask],p[mask]),false_invalid=int(((p<.5)&mask).sum())))
                if method=='logistic' and target=='current_parent_valid' and fitted is not None:
                    artifacts[li,feature]=(fitted,x[0].shape[1])
            # Structural oracle is a label-computation control, not a learned detector.
            for di in [1,2]:
                f=ds[di]['oracle_features'][:,li];p=((f[:,0]>.5)&(f[:,1]+1==f[:,2])).astype(float)
                if target=='current_parent_valid':rows.append(dict(group=group,seed=seed,n=n,loop=li+5,target=target,feature='structural_oracle',method='oracle',split=['fit','development','evaluation'][di],subset='all_nonpending',fit_count=0,fit_positive=0,source=paths[di].name,**metrics(ys[di][ms[di]],p[ms[di]])))
    pd.DataFrame(rows).to_csv(out,index=False,na_rep='NA');np.savez_compressed(out.with_suffix('.npz'),**predictions)
    meta.write_text(json.dumps(dict(analysis_version='v2_true_previous_change',prior_sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in priors},exact_injection_confidence=True),indent=2))
    print('PROBE_DONE',group,seed,n,len(rows),flush=True)

def main():
    (ROOT/'probe_parts').mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        for group in ['C','D']:
            for seed in [42,1234,2025]:
                for n in [32,128]:cohort(group,seed,n)
    parts=list((ROOT/'probe_parts').glob('*.csv'))
    if parts:pd.concat([pd.read_csv(p) for p in parts]).to_csv(ROOT/'ERROR_PROBE_RESULTS.csv',index=False,na_rep='NA')
if __name__=='__main__':main()
