"""Aggregate paired graph interventions without treating nodes as independent trials."""
import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/new/reports/bfs_phase6')
manifest=json.loads((P/'manifest.json').read_text());assert len(manifest['runs'])==27
def save(name,rows):
    with (P/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
        for r in rows:w.writerow({k:('NA' if v is None else v) for k,v in r.items()})
rows=[]
for path in sorted((P/'raw_v2').glob('*_trace.csv')):
    for r in csv.DictReader(path.open(encoding='utf-8-sig')):
        rows.append({k:(v if k in ['model','condition'] else (float(v) if v else None)) for k,v in r.items()})
key=lambda r:(r['model'],int(r['seed']),int(r['scale']),r['condition'],int(r['step']))
grouped=defaultdict(list)
lookup={}
for r in rows:grouped[key(r)].append(r);lookup[key(r)+(int(r['graph_id']),)]=r
summary=[];recover=[];confidence=[]
for (g,s,n,c,k),rr in sorted(grouped.items()):
    size=len(rr);base=dict(model=g,seed=s,scale=n,condition=c,step=k,graphs=size)
    avg=lambda name:float(np.mean([r[name] for r in rr]))
    rec=base.copy()
    for field in ['child_local_valid','child_chain_valid','child_parent_chain_valid','child_exact','upstream_local_valid','exact_fs','semantic_fs','exact_parent_accuracy','semantic_parent_accuracy','reach_accuracy','joint_node_accuracy','semantic_joint_node_accuracy','parent_changed','reach_changed','actual_parent_change_rate']:
        rec[field+'_pct']=100*avg(field)
    for field in ['invalid_parent_count','invalid_reach_count','invalid_chain_count','invalid_parent_chain_count','actual_parent_fields_changed','actual_reach_fields_changed','actual_hidden_nodes_changed']:
        rec[field+'_mean']=avg(field)
    for field in ['invalid_to_valid','valid_to_invalid','valid_to_valid','invalid_to_invalid']:rec[field+'_count']=int(sum(r[field] for r in rr))
    summary.append(rec)
    bad=[r for r in rr if not r['initial_child_valid']];good=[r for r in rr if r['initial_child_valid']]
    rate=lambda vals:float(np.mean(vals)*100) if vals else None
    retain=[]
    for r in good:
        initial=lookup[(g,s,n,c,0,int(r['graph_id']))]
        retain.append(r['child_parent']==initial['child_parent'] and r['child_reach']==initial['child_reach'])
    recover.append(dict(**base,initial_invalid_count=len(bad),initial_valid_count=len(good),recovery_pct=rate([r['child_local_valid'] for r in bad]),semantic_retention_pct=rate([r['child_local_valid'] for r in good]),regression_pct=rate([1-r['child_local_valid'] for r in good]),decoded_state_retention_pct=rate(retain),canonical_correct_pct=100*avg('child_exact')))
    if k:
        conf=base.copy()
        for field in ['candidate_probability','logit_margin','entropy','candidate_reach_probability','read_parent_mass_on_upstream','attention_child_to_upstream','hidden_rms','read_activation_rms','z_rms','parent_tensor_l1']:
            conf[field+'_mean']=avg(field)
        conf['candidate_parent_agreement_pct']=100*(1-avg('parent_changed'))
        conf['candidate_probability_delta_mean']=float(np.mean([r['candidate_probability']-lookup[(g,s,n,c,k-1,int(r['graph_id']))]['candidate_probability'] for r in rr])) if k>1 else None
        confidence.append(conf)
save('READ_COMPUTE_WRITE_TRACE.csv',rows);save('STATE_INTERVENTION_RESULTS.csv',summary);save('RECOVERY_RETENTION_RESULTS.csv',recover);save('CONFIDENCE_DYNAMICS.csv',confidence)
parentchild=[];ablation=[];causal=[];restart=[]
def compare(g,s,n,k,left,right):
    x=grouped[(g,s,n,left,k)];y={int(r['graph_id']):r for r in grouped[(g,s,n,right,k)]}
    assert len(x)==len(y)
    changes=np.array([y[int(r['graph_id'])]['child_local_valid']-r['child_local_valid'] for r in x])
    return dict(graphs=len(x),left_child_valid_pct=float(np.mean([r['child_local_valid'] for r in x])*100),right_child_valid_pct=float(np.mean([r['child_local_valid'] for r in y.values()])*100),paired_child_valid_delta_pp=float(changes.mean()*100),
        left_chain_valid_pct=float(np.mean([r['child_chain_valid'] for r in x])*100),right_chain_valid_pct=float(np.mean([r['child_chain_valid'] for r in y.values()])*100),
        left_semantic_fs_pct=float(np.mean([r['semantic_fs'] for r in x])*100),right_semantic_fs_pct=float(np.mean([r['semantic_fs'] for r in y.values()])*100),
        positive_pair_count=int((changes>0).sum()),negative_pair_count=int((changes<0).sum()),unchanged_pair_count=int((changes==0).sum()))
for g in 'ABC':
 for s in [42,1234,2025]:
  for n in [32,64,128]:
   for k in range(9):
    base=dict(model=g,seed=s,scale=n,step=k)
    x=grouped[(g,s,n,'paired_A',k)];y={int(r['graph_id']):r for r in grouped[(g,s,n,'paired_B',k)]}
    denom=sum(r['child_local_valid'] for r in x);err=sum(r['child_local_valid'] and not y[int(r['graph_id'])]['child_local_valid'] for r in x)
    parentchild.append(dict(**base,**compare(g,s,n,k,'paired_A','paired_B'),clean_valid_denominator=int(denom),error_propagation_count=int(err),error_propagation_pct=100*err/denom if denom else None))
    for mode in ['static_off','parent_read_off','hidden_off']:
        clean=compare(g,s,n,k,'paired_A',mode+'_clean');dirty=compare(g,s,n,k,'paired_D',mode+'_dirty')
        ablation.append(dict(**base,pathway=mode,clean_effect_pp=clean['paired_child_valid_delta_pp'],dirty_effect_pp=dirty['paired_child_valid_delta_pp'],difference_in_differences_pp=dirty['paired_child_valid_delta_pp']-clean['paired_child_valid_delta_pp'],normal_clean_valid_pct=clean['left_child_valid_pct'],ablated_clean_valid_pct=clean['right_child_valid_pct'],normal_dirty_valid_pct=dirty['left_child_valid_pct'],ablated_dirty_valid_pct=dirty['right_child_valid_pct'],graphs=clean['graphs']))
    for mode in ['patch_read','patch_z']:
        clean=compare(g,s,n,k,'paired_A',mode+'_clean');dirty=compare(g,s,n,k,'paired_D',mode+'_dirty')
        causal.append(dict(**base,pathway=mode,clean_effect_pp=clean['paired_child_valid_delta_pp'],dirty_effect_pp=dirty['paired_child_valid_delta_pp'],clean_valid_pct=clean['right_child_valid_pct'],dirty_valid_pct=dirty['right_child_valid_pct'],graphs=clean['graphs']))
    clean=compare(g,s,n,k,'natural_clean','hidden_patch_clean');dirty=compare(g,s,n,k,'hidden_noise','hidden_noise_patch')
    causal.append(dict(**base,pathway='patch_hidden_after_noise',clean_effect_pp=clean['paired_child_valid_delta_pp'],dirty_effect_pp=dirty['paired_child_valid_delta_pp'],clean_valid_pct=clean['right_child_valid_pct'],dirty_valid_pct=dirty['right_child_valid_pct'],graphs=clean['graphs']))
    for cond in ['natural_bad_child','paired_D']:
        restart.append(dict(**base,corruption=cond,budget='same_remaining_updates',restart_updates=k,**compare(g,s,n,k,cond,'restart')))
   for cond in ['natural_bad_child','paired_D']:
       left=grouped[(g,s,n,cond,8)];right=grouped[(g,s,n,'restart',12)]
       restart.append(dict(model=g,seed=s,scale=n,step=8,corruption=cond,budget='same_total_updates',restart_updates=12,graphs=len(left),left_child_valid_pct=float(np.mean([r['child_local_valid'] for r in left])*100),right_child_valid_pct=float(np.mean([r['child_local_valid'] for r in right])*100),paired_child_valid_delta_pp=float(np.mean([r['child_local_valid'] for r in right])-np.mean([r['child_local_valid'] for r in left]))*100,left_chain_valid_pct=float(np.mean([r['child_chain_valid'] for r in left])*100),right_chain_valid_pct=float(np.mean([r['child_chain_valid'] for r in right])*100),left_semantic_fs_pct=float(np.mean([r['semantic_fs'] for r in left])*100),right_semantic_fs_pct=float(np.mean([r['semantic_fs'] for r in right])*100),positive_pair_count=sum(y['child_local_valid']>x['child_local_valid'] for x,y in zip(left,right)),negative_pair_count=sum(y['child_local_valid']<x['child_local_valid'] for x,y in zip(left,right)),unchanged_pair_count=sum(y['child_local_valid']==x['child_local_valid'] for x,y in zip(left,right))))
save('PARENT_CHILD_ANALYSIS.csv',parentchild);save('INPUT_ABLATION_RESULTS.csv',ablation);save('CAUSAL_PATHWAY_RESULTS.csv',causal);save('RESTART_CONTROL_RESULTS.csv',restart)
# Recovery times: first and stable-through-horizon, nonrecoveries explicitly censored.
times=[]
for (g,s,n,c,k),rr in grouped.items():
 if k:continue
 horizon=12 if c=='restart' else 8
 for r in rr:
  if r['initial_child_valid']:continue
  seq=[lookup[(g,s,n,c,j,int(r['graph_id']))]['child_local_valid'] for j in range(horizon+1)]
  first=next((j for j in range(1,horizon+1) if seq[j]),None);stable=next((j for j in range(1,horizon+1) if all(seq[j:])),None)
  times.append(dict(model=g,seed=s,scale=n,condition=c,graph_id=int(r['graph_id']),first_recovery_steps=first,stable_recovery_steps=stable,censored=int(stable is None),horizon=horizon))
save('RECOVERY_TIMES.csv',times)
fig,axs=plt.subplots(3,3,figsize=(12,10))
for ax,(g,s) in zip(axs.flat,[(g,s) for g in 'ABC' for s in [42,1234,2025]]):
 rr=[r for r in summary if (r['model'],r['seed'],r['scale'],r['condition'])==(g,s,128,'paired_D') and r['step']>0]
 mat=np.array([[sum(r['invalid_to_invalid_count'] for r in rr),sum(r['invalid_to_valid_count'] for r in rr)],[sum(r['valid_to_invalid_count'] for r in rr),sum(r['valid_to_valid_count'] for r in rr)]])
 ax.imshow(mat,cmap='Blues');ax.set_xticks([0,1],['Invalid','Valid']);ax.set_yticks([0,1],['Invalid','Valid']);ax.set_title(f'{g}/{s}')
 for i in range(2):
  for j in range(2):ax.text(j,i,str(mat[i,j]),ha='center',va='center',color='red')
fig.suptitle('n128 paired_D child transitions: summed adjacent events, 32 graphs x 8 steps');fig.tight_layout();fig.savefig(P/'state_transition_matrix.png',dpi=160);plt.close(fig)
fig,axs=plt.subplots(3,3,figsize=(14,10),sharex=True,sharey=True)
for ax,(g,s) in zip(axs.flat,[(g,s) for g in 'ABC' for s in [42,1234,2025]]):
 for c,label in [('paired_A','Correct retention'),('paired_C','Child-only recovery'),('paired_D','Both-invalid recovery'),('static_off_dirty','Static-off recovery')]:
  rr=[r for r in summary if (r['model'],r['seed'],r['scale'],r['condition'])==(g,s,128,c)]
  ax.plot([r['step'] for r in rr],[r['child_local_valid_pct'] for r in rr],label=label)
 ax.set(title=f'{g}/{s}',ylim=(-3,103),xlabel='Updates after intervention',ylabel='Child locally valid (%)');ax.legend(fontsize=6)
fig.tight_layout();fig.savefig(P/'recovery_retention_curves.png',dpi=160);plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(14,4),sharey=True)
for ax,g in zip(axs,'ABC'):
 for s in [42,1234,2025]:
  rr=[r for r in parentchild if (r['model'],r['seed'],r['scale'])==(g,s,128)]
  ax.plot([r['step'] for r in rr],[r['error_propagation_pct'] if r['error_propagation_pct'] is not None else np.nan for r in rr],marker='o',label=f'seed{s}')
 ax.set(title=g,xlabel='Updates after intervention',ylabel='B invalid conditional on A valid (%)',ylim=(-3,103));ax.legend()
fig.tight_layout();fig.savefig(P/'parent_child_propagation.png',dpi=160);plt.close(fig)
fig,axs=plt.subplots(2,3,figsize=(14,7))
for ax,(s,field) in zip(axs.flat,[(s,f) for s in [1234,2025] for f in ['attention_child_to_upstream_mean','parent_tensor_l1_mean','entropy_mean']]):
 for cond in ['paired_A','paired_B','paired_C','paired_D']:
  rr=[r for r in confidence if (r['model'],r['seed'],r['scale'],r['condition'])==('C',s,128,cond)]
  ax.plot([r['step'] for r in rr],[r[field] for r in rr],label=cond)
 ax.set(title=f'C/{s}: {field}',xlabel='Updates after intervention');ax.legend(fontsize=7)
fig.suptitle('Read attention / probability write magnitude / candidate entropy (proxies)');fig.tight_layout();fig.savefig(P/'read_compute_write_dynamics.png',dpi=160);plt.close(fig)
print('COMPLETE',len(rows),'graph-step traces;',len(summary),'aggregate rows')
for r in summary:
 if r['scale']==128 and r['step']==8 and r['condition'] in ['paired_A','paired_B','paired_C','paired_D','static_off_dirty','parent_read_off_dirty','hidden_off_dirty','hidden_noise','hidden_noise_patch']:print(r['model'],r['seed'],r['condition'],r['child_local_valid_pct'],r['semantic_fs_pct'])
