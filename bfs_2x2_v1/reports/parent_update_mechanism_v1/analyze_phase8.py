import json,hashlib,os
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
def read(p):
    with np.load(p) as z:return {k:z[k] for k in z.files}
def rate(value,eligible):
    den=int(eligible.sum());num=int(value[eligible].sum());return dict(numerator=num,denominator=den,rate=num/den if den else np.nan)
def effects(x,y,eligible,rng):
    v=(x.astype(float)-y.astype(float))[eligible]
    if not len(v):return dict(paired_difference=np.nan,ci_low=np.nan,ci_high=np.nan)
    if np.all(v==v[0]):lo=hi=float(v[0])
    else:
        bs=v[rng.integers(0,len(v),(500,len(v)))].mean(1);lo,hi=np.quantile(bs,[.025,.975])
    return dict(paired_difference=float(v.mean()),ci_low=lo,ci_high=hi)
def specs(d,i,k):
    v=d['target_valid'][i];p=d['target_parent_valid'][i];g=d['graph_fs'][i];ch=d['target_chain'][i];pid=d['target_parent'][i];ones=np.ones(len(v),bool)
    gp=d['node_parent_valid'][i].all(-1)
    return {'target_valid':(v[:,k],ones),'target_parent_valid':(p[:,k],ones),'parent_recovery':(p[:,k],~p[:,0]),'parent_retention':(p[:,k],p[:,0]),'parent_regression':(~p[:,k],p[:,0]),'parent_invalid_to_valid':(p[:,k],~p[:,k-1]),'parent_valid_to_invalid':(~p[:,k],p[:,k-1]),'graph_parent_fs':(gp[:,k],ones),'graph_parent_recovery':(gp[:,k],~gp[:,0]),'graph_parent_retention':(gp[:,k],gp[:,0]),'target_recovery':(v[:,k],~v[:,0]),'target_retention':(v[:,k],v[:,0]),'target_regression':(~v[:,k],v[:,0]),'invalid_to_valid':(v[:,k],~v[:,k-1]),'valid_to_invalid':(~v[:,k],v[:,k-1]),'parent_changed':(pid[:,k]!=pid[:,k-1],ones),'initial_parent_changed':(pid[:,k]!=pid[:,0],ones),'valid_parent_change':(pid[:,k]!=pid[:,k-1],p[:,k-1]),'invalid_parent_change':(pid[:,k]!=pid[:,k-1],~p[:,k-1]),'initial_identity_retention':(pid[:,k]==pid[:,0],ones),'target_chain':(ch[:,k],ones),'graph_fs':(g[:,k],ones),'graph_recovery':(g[:,k],~g[:,0]),'graph_retention':(g[:,k],g[:,0]),'graph_regression':(~g[:,k],g[:,0]),'ever_regressed':((~v[:,1:k+1]).any(1),v[:,0]),'ever_recovered':(v[:,1:k+1].any(1),~v[:,0])}
def main():
    rows=[];trans=[];pairs=[];strata=[];checks=[];gateaudit=[];gatedepth=[];matchaudit=[];rng=np.random.default_rng(280081)
    manifests=pd.read_csv(ROOT/'STATE_PAIRS_MANIFEST.csv')
    for group in ['C','D']:
        for seed in [42,1234,2025]:
            for n in [32,128]:
                for split in ['pilot','evaluation']:
                    for experiment in ['AB','C']:
                        file=ROOT/'raw'/f'{group}_{seed}_n{n}_{split}_{experiment}.npz'
                        if not file.exists():continue
                        d=read(file);meta=json.loads(str(d['metadata']));g=len(d['graph_index']);assert g==32
                        graphdata=read(ROOT/'data'/f'n{n}_{split}.npz')
                        by={(x['condition'],x.get('method',x.get('policy')),x.get('scope',''),x.get('mode','')):i for i,x in enumerate(meta)}
                        for i,m in enumerate(meta):
                            if experiment=='AB':
                                c=m['condition'];reference='normal_feedback' if m['method'] in ['normal_feedback','parent_only','hidden_only','hidden_identity_sham'] else 'parent_only';refcond=c if reference=='parent_only' or c in ['counterfactual','placebo'] else 'canonical';base=by[refcond,reference,'','']
                            else:base=by[m['condition'],'update','all','normal']
                            common=dict(group=group,seed=seed,n=n,split=split,experiment=experiment,condition=m['condition'],intervention=m.get('method',m.get('policy')),scope=m.get('scope','target_except_global_paths'),mode=m.get('mode','feedback'),oracle=m.get('oracle',False),source=file.name,raw_case=i,reference_case=base)
                            for k in range(1,9):
                                ref=specs(d,base,k)
                                for metric,(val,elig) in specs(d,i,k).items():
                                    bv,be=ref[metric];same=np.array_equal(elig,be);eff=effects(val,bv,elig,rng) if same else dict(paired_difference=np.nan,ci_low=np.nan,ci_high=np.nan)
                                    rows.append(dict(**common,loop=k+4,metric=metric,**rate(val,elig),**eff,reference_denominator_matches=same,reference_numerator=int(bv[elig].sum()) if same else np.nan))
                                log=d['parent_logits'][i,:,k-1];ref_log=d['parent_logits'][base,:,k-1];top=np.sort(log,axis=1)[:,-2:]
                                for metric,value in [('old_parent_logit_margin',d['old_parent_margin'][i,:,k-1]),('top_two_logit_margin',top[:,1]-top[:,0]),('logit_abs_difference',abs(log-ref_log).mean(1)),('node_valid_fraction',d['node_valid'][i,:,k].mean(1)),('node_parent_valid_fraction',d['node_parent_valid'][i,:,k].mean(1)),('cache_fraction',d['cache_mask'][i,:,k-1].mean(1))]:
                                    rows.append(dict(**common,loop=k+4,metric=metric,numerator=np.nan,denominator=g,rate=float(value.mean()),paired_difference=np.nan))
                                # All-node counts have their own denominators; bootstrap remains graph-clustered.
                                vv=d['node_valid'][i];a=vv[:,0];z=vv[:,k]
                                for metric,value,elig in [('node_recovery',z,~a),('node_retention',z,a),('node_regression',~z,a)]:rows.append(dict(**common,loop=k+4,metric=metric,**rate(value,elig),paired_difference=np.nan))
                                vp=d['node_parent_valid'][i];pa=vp[:,0];pz=vp[:,k]
                                for metric,value,elig in [('node_parent_recovery',pz,~pa),('node_parent_retention',pz,pa),('node_parent_regression',~pz,pa)]:rows.append(dict(**common,loop=k+4,metric=metric,**rate(value,elig),paired_difference=np.nan))
                            for unit,key in [('target','target_valid'),('target_parent','target_parent_valid'),('graph','graph_fs'),('node','node_valid'),('node_parent','node_parent_valid'),('target_chain','target_chain')]:
                                a=d[key][i,:,0].reshape(-1);b=d[key][i,:,-1].reshape(-1);trans.append(dict(**common,unit=unit,IV=int((~a&b).sum()),VV=int((a&b).sum()),VI=int((a&~b).sum()),II=int((~a&~b).sum()),total=len(a)))
                            if experiment=='AB':
                                gg=manifests[(manifests.n==n)&(manifests.split==split)].sort_values('index');start=d['target_parent_valid'][i,:,0]
                                adj=graphdata[m['condition'] if m['condition'] in ['counterfactual','placebo'] else 'adj'];actual_parent=d['target_parent'][i,:,0];pdeg=adj.sum(-1)[np.arange(g),actual_parent];pdepth=graphdata['distance'][np.arange(g),actual_parent]
                                normal_index=by['canonical','normal_feedback','',''];progress=d['node_parent_valid'][normal_index,:,0].mean(-1)
                                for j in range(g):
                                    donor=int(d['donor_parent4'][i,j]);target=int(graphdata['target'][j]);donor_depth_ok=graphdata['distance'][j,donor]+1==graphdata['distance'][j,target]
                                    matchaudit.append(dict(**common,graph_index=j,target=target,source_node=int(graphdata['source'][j]),actual_parent=int(actual_parent[j]),actual_parent_degree=int(pdeg[j]),actual_parent_depth=int(pdepth[j]),target_degree=int(adj[j,target].sum()),target_depth=int(graphdata['distance'][j,target]),parent_valid_at4=bool(start[j]),donor_parent=donor,donor_parent_valid_original=bool(graphdata['adj'][j,target,donor]&donor_depth_ok),donor_parent_valid_recipient=bool(adj[j,target,donor]&donor_depth_ok),natural_parent_valid_fraction4=float(progress[j]),reach_fraction4=float(d['reach'][i,j,0].mean()),parent_l2=float(d['parent_perturb_norm'][i,j]),hidden_l2=float(d['hidden_perturb_norm'][i,j])))
                                for attr,values in [('target_degree',adj.sum(-1)[np.arange(g),graphdata['target']]),('depth',gg.depth.to_numpy()),('actual_parent_degree',pdeg),('actual_parent_depth',pdepth),('natural_progress_valid_fraction4',progress),('parent_perturb_norm',d['parent_perturb_norm'][i]),('hidden_perturb_norm',d['hidden_perturb_norm'][i])]:
                                    mid=np.median(values)
                                    for label,mask in [('le_median',values<=mid),('gt_median',values>mid)]:
                                        for k in [1,8]:
                                            val=d['target_parent'][i,:,k]!=d['target_parent'][i,:,0]
                                            for state,stmask in [('valid',start),('invalid',~start)]:strata.append(dict(**common,loop=k+4,stratum_variable=attr,stratum=label,cutpoint=mid,initial_parent_status=state,**rate(val,mask&stmask)))
                            if experiment=='C':
                                valid=d['node_parent_valid'][i,:,:-1];cache=d['cache_mask'][i];gateaudit.append(dict(**common,cached_valid=int((valid&cache).sum()),eligible_valid=int(valid.sum()),cached_invalid=int((~valid&cache).sum()),eligible_invalid=int((~valid).sum())))
                                depths=graphdata['distance'][:,None,:]
                                for label,mask in [('source',depths==0),('depth1',depths==1),('depth2',depths==2),('depth3plus',depths>=3)]:gatedepth.append(dict(**common,node_depth=label,cached_valid=int((valid&cache&mask).sum()),eligible_valid=int((valid&mask).sum()),cached_invalid=int((~valid&cache&mask).sum()),eligible_invalid=int((~valid&mask).sum())))
                                if m['policy']=='oracle':assert not bool((cache&~valid).any())
                                if m['mode']=='readout':assert np.array_equal(d['parent_logits'][i],d['parent_logits'][base])
                        if experiment=='AB':
                            for method in ['all_parent_off','available_feedback_off']:
                                ids=[by[c,method,'',''] for c in ['canonical','alternative','invalid_distance','invalid_nonedge']];diff=max(float(abs(d['parent_logits'][i,:,0]-d['parent_logits'][ids[0],:,0]).max()) for i in ids);assert diff<1e-5
                            sham=by['canonical','hidden_identity_sham','',''];normal=by['canonical','normal_feedback','',''];assert np.array_equal(d['parent_logits'][sham],d['parent_logits'][normal])
                            for a,b in [('canonical','alternative'),('canonical','invalid_distance'),('alternative','invalid_distance'),('invalid_distance','invalid_nonedge'),('alternative','counterfactual'),('alternative','placebo')]:
                                ia=by[a,'parent_only','',''];ib=by[b,'parent_only','',''];change=(d['target_parent'][ia,:,1]!=d['target_parent'][ib,:,1]);pairs.append(dict(group=group,seed=seed,n=n,split=split,condition_a=a,condition_b=b,mean_abs_logit_difference=float(abs(d['parent_logits'][ia,:,0]-d['parent_logits'][ib,:,0]).mean()),next_parent_differs=int(change.sum()),final_parent_differs=int((d['target_parent'][ia,:,-1]!=d['target_parent'][ib,:,-1]).sum()),final_both_valid=int((d['target_valid'][ia,:,-1]&d['target_valid'][ib,:,-1]).sum()),graphs=g,source=file.name))
                        checks.append(dict(source=file.name,cases=len(meta),graphs=g,checks_pass=True))
    df=pd.DataFrame(rows)
    for column in ['numerator','denominator','reference_numerator']:df[column]=df[column].astype('Int64')
    df.to_csv(ROOT/'CAUSAL_INTERVENTIONS.csv',index=False,na_rep='NA');df[df.metric.str.contains('recovery|retention|regression|graph_fs|graph_parent_fs')].to_csv(ROOT/'RECOVERY_RETENTION.csv',index=False,na_rep='NA');pd.DataFrame(trans).to_csv(ROOT/'TRANSITION_COUNTS.csv',index=False,na_rep='NA');pd.DataFrame(pairs).to_csv(ROOT/'PARENT_PAIR_EFFECTS.csv',index=False,na_rep='NA');pd.DataFrame(strata).to_csv(ROOT/'MATCHED_STRATA.csv',index=False,na_rep='NA');pd.DataFrame(gateaudit).to_csv(ROOT/'GATE_DEPLOYMENT_AUDIT.csv',index=False,na_rep='NA')
    df.groupby(['group','n','split','experiment','condition','intervention','scope','mode','loop','metric']).agg(seed_count=('seed','nunique'),defined_rate_seeds=('rate','count'),mean_rate=('rate','mean'),sample_sd=('rate','std'),mean_paired_effect=('paired_difference','mean'),sd_paired_effect=('paired_difference','std')).reset_index().to_csv(ROOT/'SEED_COMPARISON.csv',index=False,na_rep='NA')
    # Correctness-conditioned path interactions, always relative to Pc/H0 of that same graph/condition.
    interactions=[]
    sub=df[(df.experiment=='AB')&df.intervention.isin(['parent_only','parent_read_off','edge_parent_off','all_parent_off','available_feedback_off','matched_parent_hidden'])&df.metric.isin(['parent_changed','target_valid','initial_identity_retention'])]
    for key,part in sub.groupby(['group','seed','n','split','loop','metric']):
        v=part.set_index(['condition','intervention']).rate
        for intervention in ['parent_read_off','edge_parent_off','all_parent_off','available_feedback_off','matched_parent_hidden']:
            for clean,dirty in [('canonical','invalid_distance'),('alternative','invalid_distance'),('canonical','invalid_nonedge'),('alternative','invalid_nonedge'),('alternative','counterfactual'),('alternative','placebo')]:
                if (clean,intervention) not in v.index or (dirty,intervention) not in v.index:continue
                ce=v[clean,intervention]-v[clean,'parent_only'];de=v[dirty,intervention]-v[dirty,'parent_only'];interactions.append(dict(zip(['group','seed','n','split','loop','metric'],key),intervention=intervention,reference_condition=clean,comparison_condition=dirty,reference_effect=ce,comparison_effect=de,interaction=de-ce,interpretation='behavioral interaction; correctness not separately randomized'))
    pd.DataFrame(interactions).to_csv(ROOT/'CORRECTNESS_PATH_INTERACTIONS.csv',index=False,na_rep='NA');(ROOT/'VALIDATION.json').write_text(json.dumps(checks,indent=2));print('ANALYZED',len(checks),'files',len(df),'rows',flush=True)
    pd.DataFrame(matchaudit).to_csv(ROOT/'MATCHING_COVARIATE_AUDIT.csv',index=False)
    pd.DataFrame(gatedepth).to_csv(ROOT/'GATE_DEPTH_AUDIT.csv',index=False)
    manifests.groupby(['n','split','depth']).size().reset_index(name='graph_targets').to_csv(ROOT/'GRAPH_TARGET_DEPTH_DISTRIBUTION.csv',index=False)
if __name__=='__main__':main()
