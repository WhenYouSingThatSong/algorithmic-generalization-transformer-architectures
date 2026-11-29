"""Graph-paired statistics. Never pool graphs as training-seed replicates."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent

def read(p):
    with np.load(p) as z:return {k:z[k] for k in z.files}
def measurements(d):
    v=d['target_valid'];pv=d['target_parent_valid'];gv=d['graph_fs'];ch=d['target_chain'];parent=d['target_parent'];g=len(v)
    valid=v[:,0];invalid=~valid;ones=np.ones(g,bool);initial=parent[:,0]
    output={}
    for k in range(1,v.shape[1]):
        # Every metric's denominator is explicit and independent of the final outcome.
        specs={'target_recovery':(v[:,k],invalid),'target_retention':(v[:,k],valid),'target_regression':(~v[:,k],valid),'target_validity':(v[:,k],ones),'parent_validity':(pv[:,k],ones),'chain_validity':(ch[:,k],ones),'graph_fs':(gv[:,k],ones),'graph_recovery':(gv[:,k],~gv[:,0]),'graph_retention':(gv[:,k],gv[:,0]),'graph_regression':(~gv[:,k],gv[:,0]),'parent_changed':(parent[:,k]!=initial,ones),'original_pointer_preserved':(parent[:,k]==initial,ones),'ever_recovered':(v[:,1:k+1].any(1),invalid),'ever_regressed':((~v[:,1:k+1]).any(1),valid)}
        if 'other_nodes_all_valid' in d:specs['other_nodes_all_valid']=(d['other_nodes_all_valid'][:,k],ones)
        for metric,(value,eligible) in specs.items():output[metric,k+4]=(value.astype(float),eligible)
    return output
def countrow(value,eligible):
    den=int(eligible.sum());num=int(value[eligible].sum())
    return dict(numerator=num,denominator=den,rate=num/den if den else np.nan)
def paired(value,base,eligible,rng):
    x=(value-base)[eligible]
    if not len(x):return dict(paired_difference=np.nan,bootstrap_lo=np.nan,bootstrap_hi=np.nan)
    boot=x[rng.integers(0,len(x),(1000,len(x)))].mean(1)
    return dict(paired_difference=float(x.mean()),bootstrap_lo=float(np.quantile(boot,.025)),bootstrap_hi=float(np.quantile(boot,.975)))

def main():
    repr_rows=[];transition=[];causal_rows=[];checks=[];trajectories=[];reuse_strata=[];rng=np.random.default_rng(20261128)
    for group in ['C','D']:
        for seed in [42,1234,2025]:
            for n in [32,128]:
                p=ROOT/'raw'/f'{group}_{seed}_n{n}_evaluation.npz'
                if p.exists():
                    d=read(p)
                    assert len(d['graph_index'])==128*7
                    for ci,c in enumerate(d['conditions']):
                        mask=d['condition']==ci;x={k:d[k][mask] for k in ['target_valid','target_parent_valid','target_chain','graph_fs','target_parent','node_valid']}
                        assert len(np.unique(d['graph_index'][mask]))==128
                        expected=ci in [0,1,6];assert (x['target_valid'][:,0]==expected).all()
                        v=x['target_valid'];initial_invalid=~v[:,0];ever=v[:,1:].any(1);first=np.where(ever,v[:,1:].argmax(1)+1,99);sustained=np.array([bool(v[j,f:].all()) if f<99 else False for j,f in enumerate(first)])
                        trajectories.append(dict(group=group,seed=seed,n=n,condition=c,initial_invalid=int(initial_invalid.sum()),ever_recovered=int((initial_invalid&ever).sum()),sustained_after_first=int((initial_invalid&sustained).sum()),recovered_then_relapsed=int((initial_invalid&ever&~sustained).sum()),never_recovered=int((initial_invalid&~ever).sum()),relapsed_but_final_valid=int((initial_invalid&ever&~sustained&v[:,-1]).sum()),initial_valid=int((~initial_invalid).sum()),initial_valid_always_valid=int(v.all(1).sum()),source=p.name))
                        for (metric,loop),(value,eligible) in measurements(x).items():repr_rows.append(dict(group=group,seed=seed,n=n,condition=c,loop=loop,metric=metric,source=p.name,**countrow(value,eligible)))
                        for unit,key in [('target','target_valid'),('graph','graph_fs'),('node','node_valid'),('target_chain','target_chain')]:
                            a=x[key][:,0].reshape(-1);b=x[key][:,-1].reshape(-1)
                            transition.append(dict(group=group,seed=seed,n=n,condition=c,unit=unit,IV=int((~a&b).sum()),VV=int((a&b).sum()),VI=int((a&~b).sum()),II=int((~a&~b).sum()),denominator=len(a),source=p.name))
                    h5=d['activations'][:,0,1];base=h5[d['condition']==0]
                    assert all(np.array_equal(base,h5[d['condition']==ci]) for ci in range(7))
                    checks.append(dict(source=p.name,graphs=128,conditions=7,initial_semantics_pass=True,hidden5_identical=True))
                p=ROOT/'raw'/f'{group}_{seed}_n{n}_causal.npz'
                if p.exists():
                    d=read(p);metas=json.loads(str(d['metadata']));baseline={a['recipient']:i for i,a in enumerate(metas) if a['kind']=='baseline'}
                    for i,a in enumerate(metas):
                        bidx=baseline[a['recipient']];x={k:d[k][i] for k in ['target_valid','target_parent_valid','target_chain','graph_fs','target_parent']};bx={k:d[k][bidx] for k in x}
                        for xx,ii in [(x,i),(bx,bidx)]:
                            other=d['node_valid'][ii].copy();other[np.arange(8),:,d['target']]=True;xx['other_nodes_all_valid']=other.all(-1)
                        bm=measurements(bx)
                        for (metric,loop),(value,eligible) in measurements(x).items():
                            bv,be=bm[metric,loop];assert np.array_equal(eligible,be)
                            causal_rows.append(dict(group=group,seed=seed,n=n,kind=a['kind'],intervention=a['name'],recipient=a['recipient'],oracle_assisted=a['name'].startswith('oracle_'),loop=loop,metric=metric,source=p.name,raw_intervention_index=i,**countrow(value,eligible),**paired(value,bv,eligible,rng),baseline_numerator=int(bv[eligible].sum())))
                        logit_delta=np.abs(d['parent_logits'][i]-d['parent_logits'][bidx]);
                        for k in range(8):causal_rows.append(dict(group=group,seed=seed,n=n,kind=a['kind'],intervention=a['name'],recipient=a['recipient'],loop=k+5,metric='parent_logit_mean_abs_delta',source=p.name,raw_intervention_index=i,numerator=np.nan,denominator=8,rate=float(logit_delta[:,k].mean()),paired_difference=np.nan))
                        if a['name'] in ['full_recipient_layer1_identity_control','output_cache','output_cache_all_parent']:
                            assert np.max(logit_delta)<1e-5,(a,np.max(logit_delta))
                        if a['recipient']=='natural':
                            initial=d['graph_fs'][bidx,:,0];final=d['graph_fs'][bidx,:,-1]
                            for stratum,eligible in [('all',np.ones(8,bool)),('natural_L4_graph_valid',initial),('natural_L4_valid_L12_invalid',initial&~final),('natural_L4_invalid',~initial)]:
                                for key in ['graph_fs','target_valid','target_chain']:
                                    val=d[key][i,:,-1].astype(float);bv=d[key][bidx,:,-1].astype(float)
                                    reuse_strata.append(dict(group=group,seed=seed,n=n,intervention=a['name'],stratum=stratum,metric=key,retrospective_stratum_only=True,oracle_intervention=a['name'].startswith('oracle_'),source=p.name,**countrow(val,eligible),**paired(val,bv,eligible,rng)))
                    # Complete explicit Parent-route ablation must erase the injected Parent ID effect at computation5.
                    ix=[i for i,a in enumerate(metas) if a['name']=='all_parent_routes_off_L5'];diff=max(float(np.abs(d['parent_logits'][i,:,0]-d['parent_logits'][ix[0],:,0]).max()) for i in ix)
                    assert diff<1e-5,diff
                    checks.append(dict(source=p.name,graphs=8,interventions=len(metas),full_parent_route_diff=diff,identity_and_output_cache_pass=True))
    r=pd.DataFrame(repr_rows);r.to_csv(ROOT/'COUNTERFACTUAL_BEHAVIOR.csv',index=False,na_rep='NA');pd.DataFrame(transition).to_csv(ROOT/'COUNTERFACTUAL_TRANSITIONS.csv',index=False,na_rep='NA')
    pd.DataFrame(trajectories).to_csv(ROOT/'TRAJECTORY_OUTCOMES.csv',index=False,na_rep='NA')
    pd.DataFrame(reuse_strata).to_csv(ROOT/'REUSE_NATURAL_STRATA.csv',index=False,na_rep='NA')
    c=pd.DataFrame(causal_rows)
    if len(c):
        c.to_csv(ROOT/'ALL_CAUSAL_RESULTS.csv',index=False,na_rep='NA')
        for kind,name in [('interchange','INTERCHANGE_RESULTS.csv'),('path','PATH_PATCHING_RESULTS.csv'),('reuse','STATE_REUSE_RESULTS.csv')]:c[c.kind.isin([kind,'baseline'])].to_csv(ROOT/name,index=False,na_rep='NA')
        agg=c.groupby(['group','n','kind','intervention','recipient','loop','metric'],dropna=False).agg(seed_count=('seed','nunique'),mean_rate=('rate','mean'),sample_sd=('rate','std'),mean_paired_difference=('paired_difference','mean'),sd_paired_difference=('paired_difference','std')).reset_index();agg.to_csv(ROOT/'CAUSAL_SEED_COMPARISON.csv',index=False,na_rep='NA')
        interactions=[]
        for keys,part in c[(c.kind=='path')&c.metric.isin(['parent_changed','target_validity'])].groupby(['group','seed','n','intervention','loop','metric']):
            pp=part.set_index('recipient')
            for clean in ['canonical','alternative']:
                for dirty in ['invalid_distance','invalid_nonedge']:
                    if clean in pp.index and dirty in pp.index:interactions.append(dict(zip(['group','seed','n','intervention','loop','metric'],keys),clean=clean,dirty=dirty,clean_effect=pp.loc[clean,'paired_difference'],dirty_effect=pp.loc[dirty,'paired_difference'],difference_in_differences=pp.loc[dirty,'paired_difference']-pp.loc[clean,'paired_difference'],interpretation='conditional behavior; not identified correctness causality'))
        pd.DataFrame(interactions).to_csv(ROOT/'STATE_VALIDITY_INTERACTIONS.csv',index=False,na_rep='NA')
    if len(r):r.groupby(['group','n','condition','loop','metric']).agg(seed_count=('seed','nunique'),mean_rate=('rate','mean'),sample_sd=('rate','std')).reset_index().to_csv(ROOT/'BEHAVIOR_SEED_COMPARISON.csv',index=False,na_rep='NA')
    (ROOT/'RESULT_VALIDATION.json').write_text(json.dumps(checks,indent=2));print('RESULTS_ANALYZED',len(repr_rows),len(causal_rows),len(checks),flush=True)
if __name__=='__main__':main()
