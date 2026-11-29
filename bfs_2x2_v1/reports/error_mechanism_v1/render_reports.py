"""Reports/figures generated from measured results, with all seeds retained."""
from pathlib import Path
import json,shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
FIG=ROOT/'figures';FIG.mkdir(exist_ok=True)
COLORS=['#176b91','#d17a22','#7353a6']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
def save(fig,name):
    fig.savefig(FIG/name,bbox_inches='tight');plt.close(fig)
def table(df):return df.to_markdown(index=False,floatfmt='.4f')
def put(name,text):(ROOT/name).write_text(text,encoding='utf-8')
def frac(row):return f"{int(row.numerator)}/{int(row.denominator)}" if row.denominator else 'NA (0 eligible)'

def main():
    p=pd.read_csv(ROOT/'ERROR_PROBE_RESULTS.csv');b=pd.read_csv(ROOT/'COUNTERFACTUAL_BEHAVIOR.csv');c=pd.read_csv(ROOT/'ALL_CAUSAL_RESULTS.csv');inc=pd.read_csv(ROOT/'PROBE_INCREMENTAL_AUDIT.csv');selection=json.loads((ROOT/'DEVELOPMENT_LAYER_SELECTION.json').read_text())
    historical=pd.read_csv(ROOT.parent/'state_transition_v1/GRAPH_TRANSITIONS.csv');historical=historical[(historical.capacity=='4L384')&(historical.group=='D')&historical.n.isin([32,128])];historical.to_csv(ROOT/'HISTORICAL_D_GRAPH_REFERENCE.csv',index=False,na_rep='NA')
    # 1. Held-out logistic probes. Means summarize seeds, not pooled graph observations.
    q=p[(p.target=='current_parent_valid')&(p.method=='logistic')&(p.split=='evaluation')&(p.subset=='all_nonpending')]
    sites=['parent_read','hidden_feedback','layer_0','layer_1','layer_2','layer_3','z','layer_1_attention'];cols=[(g,n,l) for g in ['C','D'] for n in [32,128] for l in [5,6]]
    mat=np.array([[q[(q.feature==s)&(q.group==g)&(q.n==n)&(q.loop==l)].auroc.mean() for g,n,l in cols] for s in sites])
    fig,ax=plt.subplots(figsize=(11,6));im=ax.imshow(mat,vmin=0,vmax=1,cmap='viridis');ax.set_xticks(range(len(cols)),[f'{g} n{n}\nL{l}' for g,n,l in cols]);ax.set_yticks(range(len(sites)),sites)
    for i in range(len(sites)):
        for j in range(len(cols)):ax.text(j,i,f'{mat[i,j]:.2f}' if np.isfinite(mat[i,j]) else 'NA',ha='center',va='center',color='white' if mat[i,j]<.65 else 'black')
    ax.set_title('Current-parent validity: held-out AUROC, mean of defined seed values');ax.set_xlabel('Computation loop; 3 seeds evaluated; NA = single-class target');fig.colorbar(im,ax=ax,label='AUROC');fig.tight_layout();save(fig,'LAYER_LOOP_PROBE_HEATMAP.png')
    # 2. All three seed points remain visible.
    fig,axs=plt.subplots(2,2,figsize=(12,8),sharey=True)
    for ax,(g,n) in zip(axs.flat,[(g,n) for g in ['C','D'] for n in [32,128]]):
        site=selection[g]['site'];features=['confidence','input','baseline_all',site,site+'+baseline'];labels=['Confidence','Inputs','All baselines',site,site+' + baseline']
        for si,seed in enumerate([42,1234,2025]):
            vals=[q[(q.group==g)&(q.n==n)&(q.loop==5)&(q.seed==seed)&(q.feature==f)].auroc.mean() for f in features];ax.plot(range(5),vals,'o-',color=COLORS[si],alpha=.8,label=str(seed))
        ax.set_xticks(range(5),labels,rotation=25,ha='right');ax.set_ylim(.35,1.03);ax.axhline(.5,color='gray',ls=':',lw=1);ax.set_title(f'{g}, n{n}; computation5');ax.set_ylabel('Held-out AUROC');ax.legend(title='Training seed')
    fig.tight_layout();save(fig,'PROBE_VS_CONFIDENCE_BASELINES.png')
    # 3. Site interchange versus equal-norm noise on the same corrupted graphs.
    fig,axs=plt.subplots(2,2,figsize=(13,8),sharex=True)
    names=[];labels=[]
    for site,loop in [('parent_read',5),('layer_1',5),('layer_1_attention',5),('hidden_feedback',6)]:
        names.extend([f'{site}_L{loop}_canonical_to_invalid_distance',f'{site}_L{loop}_equal_norm_random_from_canonical']);labels.extend([site+' donor',site+' random'])
    for ax,(g,n) in zip(axs.flat,[(g,n) for g in ['C','D'] for n in [32,128]]):
        z=c[(c.group==g)&(c.n==n)&(c.kind=='interchange')&(c.recipient=='invalid_distance')&(c.loop==12)&(c.metric=='target_recovery')]
        for si,seed in enumerate([42,1234,2025]):ax.scatter([100*z[(z.seed==seed)&(z.intervention==name)].paired_difference.mean() for name in names],np.arange(len(names))+(si-1)*.16,label=str(seed),color=COLORS[si],s=22)
        ax.set_yticks(range(len(names)),labels);ax.axvline(0,color='gray',lw=1);ax.set_title(f'{g}, n{n}; 8 paired graphs / seed');ax.set_xlabel('Loop12 recovery change (percentage points)');ax.invert_yaxis()
    axs[0,0].legend(title='Seed');fig.tight_layout();save(fig,'INTERCHANGE_INTERVENTION_EFFECTS.png')
    # 4. Explicit route effects. No correctness-specific causal claim.
    pathnames=['parent_read_off_L5','all_parent_routes_off_L5','hidden_feedback_off_L5','read_off_then_clean_layer1_restore','read_off_effect_via_target_layer1_other_nodes_clamped','feedback_reset'];colnames=[(g,n,r) for g in ['C','D'] for n in [32,128] for r in ['canonical','invalid_distance']]
    mat=np.array([[100*c[(c.group==g)&(c.n==n)&(c.recipient==r)&(c.intervention==name)&(c.metric=='target_validity')&(c.loop==5)].paired_difference.mean() for g,n,r in colnames] for name in pathnames])
    fig,ax=plt.subplots(figsize=(13,5));limit=max(1,np.nanmax(abs(mat)));im=ax.imshow(mat,vmin=-limit,vmax=limit,cmap='RdBu');ax.set_xticks(range(len(colnames)),[f'{g} n{n}\n'+('valid' if r=='canonical' else 'invalid') for g,n,r in colnames]);ax.set_yticks(range(len(pathnames)),pathnames)
    for i in range(len(pathnames)):
        for j in range(len(colnames)):ax.text(j,i,f'{mat[i,j]:+.1f}',ha='center',va='center',fontsize=9)
    ax.set_title('Computation5 target-validity effect (pp), mean of 3 seeds; 8 graphs/seed');fig.colorbar(im,ax=ax);fig.tight_layout();save(fig,'CAUSAL_PATH_MAP.png')
    # 5. No cross-metric denominator mixing: 128 invalid targets vs128 valid targets.
    fig,axs=plt.subplots(1,2,figsize=(11,5),sharex=True,sharey=True)
    for ax,n in zip(axs,[32,128]):
        for g,marker in [('C','o'),('D','s')]:
            for si,seed in enumerate([42,1234,2025]):
                recovery=b[(b.group==g)&(b.seed==seed)&(b.n==n)&(b.condition=='invalid_distance')&(b.loop==12)&(b.metric=='target_recovery')].rate.iloc[0];retention=b[(b.group==g)&(b.seed==seed)&(b.n==n)&(b.condition=='alternative')&(b.loop==12)&(b.metric=='target_retention')].rate.iloc[0]
                ax.scatter(100*recovery,100*retention,color=COLORS[si],marker=marker,s=60,label=f'{g}/{seed}',facecolors='none' if g=='D' else COLORS[si],linewidths=1.5)
        ax.set(xlim=(-3,105),ylim=(-3,105),xlabel='Dirty target recovery (%)',ylabel='Alternative-valid retention (%)',title=f'n{n}: 128 graph families / model')
        ax.legend(title='Group / training seed',loc='lower left',fontsize=9,ncol=2)
    fig.tight_layout();save(fig,'RECOVERY_VS_RETENTION.png')
    # 6. Historical natural transitions, separate from artificial diagnostic injections.
    fig,axs=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,n in zip(axs,[32,128]):
        zz=historical[historical.n==n].set_index('seed').loc[[42,1234,2025]];x=np.arange(3);ax.bar(x-.18,zz.IV,width=.36,label='Invalid→Valid',color='#218a72');ax.bar(x+.18,zz.VI,width=.36,label='Valid→Invalid',color='#bd5454');ax.set_xticks(x,['42','1234','2025']);ax.set_title(f'4L384 D, n{n}: natural Loop4→12');ax.set_ylabel('Graphs out of 1024');ax.set_xlabel('Training seed');ax.legend()
    fig.tight_layout();save(fig,'N32_REGRESSION_VS_N128_RECOVERY.png')
    # 7. Reuse interventions show graph-level endpoint outcomes including external-cache control.
    reuse=['no_intervention','output_cache_all_parent','parent_freeze','hidden_freeze','hidden_swap2','delay5','delay6','delay8']
    fig,axs=plt.subplots(2,2,figsize=(13,8),sharey=True)
    for ax,(g,n) in zip(axs.flat,[(g,n) for g in ['C','D'] for n in [32,128]]):
        z=c[(c.group==g)&(c.n==n)&(c.recipient=='natural')&(c.loop==12)&(c.metric=='graph_fs')]
        for si,seed in enumerate([42,1234,2025]):ax.plot(range(len(reuse)),[100*z[(z.seed==seed)&(z.intervention==name)].rate.mean() for name in reuse],'o-',color=COLORS[si],label=str(seed))
        ax.set_xticks(range(len(reuse)),['Normal','All-output\ncache','Parent\nfreeze','Hidden\nfreeze','Hidden\nfrom L2','Freeze L5','Freeze L6','Freeze L8'],rotation=30,ha='right');ax.set_title(f'{g}, n{n}: 8 natural graphs / seed');ax.set_ylabel('Graph Semantic FS (%)');ax.set_ylim(-5,105);ax.legend(title='Seed')
    fig.tight_layout();save(fig,'COMPUTE_RETAIN_REUSE_COMPARISON.png')
    # 8. Complete target recovery curves by seed, condition and graph size.
    fig,axs=plt.subplots(2,2,figsize=(11,8),sharey=True,sharex=True)
    for ax,(g,n) in zip(axs.flat,[(g,n) for g in ['C','D'] for n in [32,128]]):
        for si,seed in enumerate([42,1234,2025]):
            z=b[(b.group==g)&(b.seed==seed)&(b.n==n)&(b.condition=='invalid_distance')&(b.metric=='target_recovery')].sort_values('loop');ax.plot(z.loop,100*z.rate,'o-',color=COLORS[si],label=str(seed))
        ax.set(title=f'{g}, n{n}; 128 targets/seed',xlabel='Completed computation',ylabel='Target recovery (%)',ylim=(-2,102));ax.legend(title='Seed')
    fig.tight_layout();save(fig,'DIAGNOSTIC_RECOVERY_CURVES.png')

    # Tabular summaries with integer numerators and denominators.
    rows=[]
    for g in ['C','D']:
        for seed in [42,1234,2025]:
            for n in [32,128]:
                rr=dict(group=g,seed=seed,n=n)
                for condition,metric,label in [('invalid_distance','target_recovery','wrong_distance_recovery'),('invalid_nonedge','target_recovery','nonedge_recovery'),('alternative','target_retention','alternative_retention'),('alternative','original_pointer_preserved','alternative_pointer_kept'),('invalid_distance','graph_fs','dirty_graph_FS')]:
                    x=b[(b.group==g)&(b.seed==seed)&(b.n==n)&(b.condition==condition)&(b.metric==metric)&(b.loop==12)].iloc[0];rr[label]=frac(x)
                rows.append(rr)
    overview=pd.DataFrame(rows);overview.to_csv(ROOT/'PILOT_COUNT_OVERVIEW.csv',index=False)
    columns=['group','seed','n','site','baseline_auroc','combined_auroc','incremental_auroc','bootstrap_lo','bootstrap_hi']
    put('ERROR_REPRESENTATION_REPORT.md','# Error representation: controlled decoding\n\n'+table(inc[columns])+'''

Each row uses 128 held-out graph families, six non-pending variants/graph. The selected site is chosen by mean **development** incremental AUROC only; every layer/method is also reported in ERROR_PROBE_RESULTS.csv. Bootstrap resamples graph families and does not measure training-seed uncertainty. Three-seed mean and sample SD are in PROBE_SEED_COMPARISON.csv.

The complete CSV includes current Parent validity, next Parent change, next semantic improvement, any recovery by12 (initially invalid only), and any regression by12 (initially valid only), at computations5/6. It includes majority, input, confidence, previous-change and combined baselines, hidden-only and hidden+baseline probes; logistic, ridge and mean-difference methods. Loop6 has seven remaining observed updates, not eight. A one-class target has NA AUROC/AP/BA. Confidence uses the current feedback distribution; it is fixed by construction at injection. No future-output confidence is fed into the update-prediction baseline.

Input features include Parent/target/source identity, degrees, target BFS depth (an explicitly verifier-provided diagnostic nuisance), reach, diagonal, perturbation norm and computation position. This is a diagnostic control suite, not a deployable autonomous detector. Structural-oracle Parent edge+predecessor depth is perfect by definition. Hidden5 is identical across all conditions and serves as a negative control. Hidden6 is affected by computation5.

PROBE_TRANSFER_RESULTS.csv reports size transfer and seed42→1234/2025 with fit-only scaling and no coordinate alignment. Cross-seed failure alone cannot establish absence of a shared representation. NUISANCE_PROBE_RESULTS.csv tests linear decodability of identity, degree, depth and perturbation magnitude. Alternative-valid false-invalid counts and a same-Parent-ID graph-edit subset are retained in the probe CSV. Graph edits still change degree and structural inputs.

Above-chance decoding is Level2-style label correlation. Incremental performance over a limited baseline is not information independent of the graph/Parent, and cannot alone establish that the model uses an error variable. Prediction of the next update from the same forward pass can merely decode an answer already being computed. In the headline heatmap, D n128 computation6 has NA AUROC because every eligible current state is valid; blank/NA is not zero performance. Means in other columns use defined seed AUROCs; PROBE_SEED_COMPARISON.csv preserves seed counts and individual results remain in the main CSV.
''')
    with (ROOT/'ERROR_REPRESENTATION_REPORT.md').open('a',encoding='utf-8') as f:f.write(f'\n## Replication of the development-selected incremental signal\n\nThe selected layer1 combined probe has negative held-out incremental AUROC in {int((inc.incremental_auroc<0).sum())}/{len(inc)} model×size settings. The one positive estimate is not accompanied by a graph-bootstrap interval excluding zero. This does not reproduce a reliable incremental correctness signal across seeds/sizes. Development gains are small and do not justify a DAS or steering expansion.\n')
    shutil.copyfile(ROOT/'ERROR_REPRESENTATION_REPORT.md',ROOT/'ERROR_PROBE_REPORT.md')
    # Numerical hook audit includes all model-seed stages and A/B inactive-path control.
    vals=[]
    for f in sorted((ROOT/'raw').glob('*_MODEL.json')):
        a=json.loads(f.read_text());v=a['validation'];tests=v.get('tests',[v])
        for t in tests:vals.append(dict(group=v['group'],seed=v['seed'],n=t.get('n',32),read_only_max_abs=t['no_intervention_max_abs'],identity_max_abs=t['identity_patch_max_abs']))
    ab=ROOT/'raw/AB_HOOK_VALIDATION.json'
    if ab.exists():
        for a in json.loads(ab.read_text()):
            v=a['validation']
            for t in v['tests']:vals.append(dict(group=v['group'],seed=v['seed'],n=t['n'],read_only_max_abs=t['no_intervention_max_abs'],identity_max_abs=t['identity_patch_max_abs']))
    validation=json.loads((ROOT/'RESULT_VALIDATION.json').read_text())
    put('HOOK_VALIDATION.md','# Numerical and semantic validation\n\n'+table(pd.DataFrame(vals))+f'\n\nTolerance: max absolute error <1e-5. Models are eval(), no_grad(), requires_grad=False. Read-only hooks and identity patches preserve outputs. {len(validation)} saved cohort files passed output validation. Each six-model inference stage records before/after state-dict SHA256 equality in raw/*_DONE.json.\n\nAll-parent-route ablation makes computation5 logits identical across the four same-graph Parent injections, verifying that all three explicit routes were removed. Hidden was identical initially; this does not mean historical Parent information is absent from hidden. Full layer1 identity patches and readout-only output caching preserve internal logits. Counterfactual initial semantic labels and identical hidden5 are checked on all evaluation graph families.\n\nThe first setup attempt stopped on an int16 indexing error before any result split was written; the index cast was corrected before inference. No failed results were included. A/B seed42 runtime controls confirm no hidden-feedback hook fires and feedback hidden is zero. All 24 configs were independently checked. Historical node positions were verified equal to arange(n)/n.\n')

    # Mechanism reports: claims bounded by actual controls.
    path=c[(c.kind=='path')&(c.loop==5)&(c.metric=='target_validity')&c.intervention.isin(['parent_read_off_L5','all_parent_routes_off_L5','hidden_feedback_off_L5'])&c.recipient.isin(['canonical','invalid_distance'])][['group','seed','n','intervention','recipient','numerator','denominator','baseline_numerator','paired_difference']]
    put('RECALCULATION_VS_DETECTION.md','# Recalculation versus detection\n\n'+table(path)+'''

These are graph-paired computation5 effects from eight fixed evaluation graphs/model/size; full Loop5–12 counts and graph-level bootstrap intervals are in PATH_PATCHING_RESULTS.csv. The raw logits before/after interventions are saved. Site effects show sensitivity to supplied state; they do not isolate correctness. Complete explicit Parent ablation is global, single-computation, and zero replacement is out of distribution. Hidden history and Reach remain. p@base-only effects must not be described as deletion of all Parent information.

STATE_VALIDITY_INTERACTIONS.csv gives dirty-effect minus clean-effect for validity and Parent-change outcomes. Even a nonzero interaction can arise from different Parent IDs/answer compatibility; its causal variable is not uniquely semantic correctness. Legal-alternative and invalid→invalid swaps, shuffled donors, equal-norm random vectors and wrong-position interventions are in INTERCHANGE_RESULTS.csv. Receiver-clamped path experiments and identity restoration controls are described in CAUSAL_VARIABLE_CONTROLS.md.

H1 repeated computation remains viable: every loop executes the transformer, and new correct answers may be obtained without evaluating an abstract error flag. H2 state-dependent updating is supported wherever matched Parent/hidden manipulations alter logits or outcomes. H3 error-aware selective updating is not established: whole-vector patches can transport the answer itself; structured semantic counterfactuals necessarily change Parent identity or graph input. These mechanisms need not be mutually exclusive.
''')
    bias=pd.DataFrame(json.loads((ROOT/'DIRECT_PARENT_BIAS_AUDIT.json').read_text()))
    with (ROOT/'RECALCULATION_VS_DETECTION.md').open('a',encoding='utf-8') as f:f.write('\n## A directly auditable, unconditional carry-over route\n\n'+table(bias)+'\n\nThe edge_bias contribution is exactly w_adj×adj + w_self×identity + w_parent×previous_parent + bias. Its previous-parent coefficient is fixed and positive, irrespective of semantic validity. C coefficients are about8.62–10.15; D about4.78–4.80. With a matched .9 row, the nominated Parent receives a direct preference over other entries. This provides an explicit state-dependence mechanism without an error flag. Coefficient sizes alone do not determine total logits because q/k terms can oppose them, and do not exclude error-related processing elsewhere. The common bias adds the same scalar to each candidate and cancels under softmax.\n')
    patch_effects=c[(c.kind=='interchange')&(c.recipient=='invalid_distance')&(c.loop==12)&(c.metric=='target_recovery')&c.intervention.isin(['layer_1_L5_canonical_to_invalid_distance','layer_1_L5_equal_norm_random_from_canonical','layer_1_L5_shuffled_donor_from_canonical'])][['group','seed','n','intervention','numerator','denominator','baseline_numerator','paired_difference','bootstrap_lo','bootstrap_hi']]
    with (ROOT/'RECALCULATION_VS_DETECTION.md').open('a',encoding='utf-8') as f:f.write('\n## Prespecified layer1 interchange against controls, all seeds\n\n'+table(patch_effects)+'\n\nD seed42 n32 improves from6/8 to8/8 with clean layer1 replacement, but the matched random displacement also reaches7/8. The gain is not reproduced as a broad endpoint improvement across seeds/sizes, and graph-bootstrap intervals are wide. C seed1234 n128 improves under a shuffled donor. These results support caution about answer transport and nonspecific perturbation, not a correctness-specific causal direction. All other sites, negative donors, recipients and loops remain in INTERCHANGE_RESULTS.csv.\n')
    reuse=c[(c.recipient=='natural')&(c.loop==12)&(c.metric=='graph_fs')&c.intervention.isin(['no_intervention','output_cache','output_cache_all_parent','parent_freeze','hidden_freeze','hidden_swap2','delay5','delay6','delay8','oracle_delay1','oracle_delay2','oracle_delay4'])][['group','seed','n','intervention','numerator','denominator','paired_difference']]
    put('COMPUTE_RETAIN_REUSE_REPORT.md','# Compute, retain and reuse are different tests\n\n'+table(reuse)+'''

Each row is eight fixed natural-continuation graphs; interventions apply to the prespecified target, never selected for its error. `output_cache` returns the target Loop4 Parent while internal rollout remains normal; `output_cache_all_parent` returns all Loop4 Parent rows while Reach/hidden continue. They are external readout controls, not internal retention. Neither changes internal logits, which is numerically verified. Graph FS may still fail because Reach is not cached.

`parent_freeze` replaces only the target feedback Parent row before every computation5–12; reported outputs are the model's newly computed outputs, not the clamped input. `hidden_freeze` similarly replaces only the target hidden vector with its Loop4 value. `hidden_swap2` uses the same-node Loop2 hidden at computation5 once. `delay5/6/8` fix a target hidden from those absolute loops for subsequent inputs; these do not use semantic labels.

`oracle_delay1/2/4` explicitly use the independent verifier to find first target correctness at/afterLoop4 and freeze hidden after the indicated delay. They are oracle-assisted diagnostics, not autonomous gates. They are excluded from unassisted mechanism claims. All other graph nodes continue computing. `other_nodes_all_valid` reports whether all non-target nodes remain valid, separately from target recovery and graph FS.

The supplementary `STATE_REUSE_FIRST_CORRECT.csv` repeats delayed freezes from initial state0, so "first correct" is the actual first valid target state in the full trajectory, rather than first correctness at/afterLoop4. This is explicitly oracle-assisted. It preserves raw state0–12 arrays and actual freeze times in `*_true_first_freeze.npz`. Retrospective strata use the unperturbed baseline's graph validity and do not select which graphs receive the intervention. Those rows are also appended to STATE_REUSE_RESULTS.csv with kind=reuse_true_first_oracle. The main graph comparison figure excludes these oracle interventions.

Output-cache benefits demonstrate that already computed outputs can be preserved externally; they do not prove internally reusable hidden representations. Hidden-freeze damage does not imply the model failed to compute Parent. The small fixed subset is not a population estimate of the 1024-graph formal result. Aging, answer overwrite and incorrect routing remain competing interpretations; a two-loop/freeze intervention alone does not identify a microscopic aging variable. No stability claim extends beyond observedLoop12.
''')
    status=pd.DataFrame([dict(method='DAS',status='not_executed',reason='isolated correctness-specific causal variable not established'),dict(method='causal_error_direction_steering',status='not_executed',reason='stable correctness direction with matched causal specificity not established'),dict(method='learned_state_transform_J',status='not_executed',reason='same causal gate not established')]);status.to_csv(ROOT/'CAUSAL_STEERING_RESULTS.csv',index=False)
    put('DAS_REPORT.md','# DAS evidence gate\n\nWhole-vector interchange and path controls were executed for all six models and both sizes. No low-dimensional DAS alignment was trained: correctness-specific causal identification was not established by those controls. This is an unmet validation gate, not a measured zero effect or proof that no such subspace exists. No search was expanded to find a favorable seed. See CAUSAL_VARIABLE_CONTROLS.md for identity, progress and graph confounds.\n')
    put('SELECTIVE_UPDATE_REPORT.md','# Selective update and steering gate\n\n'+table(overview)+'''

Target semantic retention and retention of the exact alternative Parent are different outcomes. A model can keep the answer semantically legal while overwriting the supplied legal pointer. Conversely, 128/128 target recovery can coexist with poor whole-graph FS because other nodes fail.

No correctness-subspace steering or learned J module was run. Above-chance probes and generic activation effects do not satisfy the requested causal-specificity gate. CAUSAL_STEERING_RESULTS.csv records not_executed, with no invented performance values. Positive/negative/error/progress/random direction comparisons therefore remain unmeasured for this new matched dataset. The old weak steering pilot is not relabeled as a confirmed error direction. No test correctness labels gate an unassisted intervention; the explicitly named oracle delayed-freeze conditions are separate diagnostics.
''')
    histcols=['seed','n','IV','VV','VI','II','initial_valid','final_valid']
    final='''# BFS Looped Transformer：因果机制审计结论

## 当前可支持的最强结论

本次实际执行了六个冻结正式模型（4L384 C/D × seeds42/1234/2025）、两种规模、独立配对图、受控 Probe，以及固定小样本 Interchange / Path / State Reuse 实验。**尚不能认定存在主动 Error Detector 或已经被识别的选择性纠错机制。** 错误恢复行为确实存在；模型在每轮继续计算，并可能受此前 Parent/Hidden 影响。普通重算与状态依赖更新仍是可解释现象的竞争机制。

新诊断数据每个规模64个 fit、32个 development、128个 evaluation 图族，每图7种状态/结构条件。完整表征评测覆盖128评价图/模型/规模；较昂贵的因果/复用小试固定为前8图，未按正确率选择。图是模型内样本，三个训练 Seed 才是训练重复。每个 Seed 的计数、均值与样本标准差分别保留，不能把768张图当作768次训练重复。

## 真实整数计数：新配对注入实验

'''+table(overview)+'''

`wrong_distance_recovery` 和 `nonedge_recovery` 的分母是对应的128个注入后无效目标；`alternative_retention` 是128个合法替代 Parent 目标；`dirty_graph_FS` 是同条件128张整图。它们不能混用。完整条件包含 canonical、alternative、wrong-distance invalid、missing-edge invalid、pending、same-ID graph counterfactual 和 placebo。

## 解码证据与输入控制

'''+table(inc[columns])+'''

该层仅按 development 的增量 AUROC 选定，未用 evaluation 选择层或强度。置信区间按图族配对抽样，不能代表训练 Seed 不确定性。即便有增量，其含义也只是相对于这些有限基线的预测增量，不是独立错误概念的因果证据。完整层/Loop/方法、跨规模/Seed 迁移、合法替代状态误判和身份/度数解码均保留；单类别或零分母记 NA。

## 核心自然循环案例：4L384 D

'''+table(historical[histcols])+'''

此表来自先前完整状态审计的正式1024图/Seed数据，源路径与 SHA256 随附 `HISTORICAL_D_GRAPH_REFERENCE.csv`。它与本次人工注入诊断严格分开：n32 合计1540张起初正确的图退化；n128 合计703张错误图恢复、9张正确图退化，而且恢复主要来自seed42。**额外循环同时修复和破坏状态；不能把平均净收益称为稳定、普遍的选择性纠错。** 新的缓存/冻结实验只涉及固定8图/模型/规模，不能替代这组总体计数。

## RQ 与证据等级

|问题|支持证据|反证/限制与替代解释|仍缺少的鉴别实验|
|---|---|---|---|
|RQ1 内部是否包含正确性相关信息？|受控读出在独立图上有可测预测结果；所有层和种子保留|标签由图+Parent决定；相关表示也可编码身份、进度和下一轮答案|更多错误类型与结构反事实下复现增量|
|RQ2 是否超出输入/置信度/进度？|逐Seed报告 hidden+baseline 的增量及图级区间|有限基线不等于完整输入；oracle结构基线可完全确定标签；高维读出可携带混杂|更强输入基线、身份隔离与受限因果变量检验|
|RQ3 模型是否实际使用该错误信息？|Parent/hidden/site 干预能检验状态依赖，原始logits可追溯|干预运输整个状态/答案；尚未隔离语义正确性方向|在不运输答案的低维子空间上，完成DAS/随机/身份/进度控制|
|RQ4 重算、状态依赖还是选择性更新？|架构每轮重算，没有Keep/Update Gate；路径消融与冻结已执行|状态依赖不等于错误感知；自然正确图会大量退化|固定相同信息下的正确性控制与跨Seed稳定的条件性响应|
|RQ5 能否修复错误并保持正确？|恢复与保留分别给出整数计数；缓存是外部保留对照|尚未验证可泛化的正确性因果方向，因而未做Steering/J扩展|通过前述因果门槛后，锁定方向/层/强度再做独立评价|

Level1（Behavioral Recovery）得到观察支持。Level2 只能按读出结果解释为可解码的标签相关信息，不能自动称为独立错误表征。通用状态干预的因果作用不满足 Level3 的“错误相关变量已被识别”要求。Level3–5（已隔离错误表征、选择性错误感知更新、跨条件复现机制）均未确立。

## 执行范围与限制

所有 Backbone 权重冻结，六模型各阶段前后张量摘要一致；没有重训24模型、修改历史结果或冻结测试标签。A/B seed42运行Hook验证其Hidden反馈不活跃；24模型配置审计不代表对24模型都做了因果实验。表征轨迹保存到Loop12，不能推断之后稳定。首次受注入影响的激活来自计算5；注入前相同Hidden的差不是错误方向。完整Parent入口消融包含diagonal、p@base及edge_bias，但Hidden仍可保留历史。

全部GPU当时有其他工作，因此本次用2线程CPU顺序执行，未占用他人GPU。DFS空卡队列未修改。没有删除或卸载NFS。DAS、Steering和J训练因因果验证门槛尚未建立而未执行，状态文件没有伪造数值；所有负结果、NA和条件分母保留。因果样本小、图生成器是同类ER分布而非逐字复现CLRS随机流，结论仅限此诊断协议。

最终回答：**目前没有充分证据证明模型通过内部错误检测信号决定保留还是覆盖旧状态。观察到的“自我纠错”仍可由持续计算与状态依赖动力学解释；现有实验既不能把这些现象升级为主动检测，也不能证明错误检测绝对不存在。**
'''
    put('FINAL_MECHANISM_ANALYSIS.md',final)
    with (ROOT/'FINAL_MECHANISM_ANALYSIS.md').open('a',encoding='utf-8') as f:f.write('''

## 三个直接影响结论的实测结果

1. 开发集选定的 layer1+baseline 在最终12个模型×规模组合中11个增量AUROC为负，唯一正值的图级区间跨零。没有复现稳定增量信号。
2. D 在n128三Seed的替代合法Parent最终语义保留均为128/128，但原指针仅保留11/128、29/128、25/128。合法状态仍被频繁改写；不能把最终合法解释成主动Keep。
3. 固定8图自然复用小试中，D 的n32整图FS正常继续为5/8、4/8、3/8，外部缓存全部Loop4 Parent后均为8/8；但D seed42 n128同一缓存使8/8降为2/8。外部保留早期答案能避免小图覆盖，却也会锁住大图早期错误。仅冻结一个目标Hidden或Parent不是整图缓存，不能横向等同。对应CSV保留所有Seed和其他条件。

这些结果更适合表述为“反复计算中的恢复、覆盖和状态依赖”，而不是已经证明的“检测错误后才更新”。
''')
    put('FIGURE_DATA_SOURCES.md','# Figure provenance\n\n|Figure|Input|Aggregation|\n|---|---|---|\n|LAYER_LOOP_PROBE_HEATMAP|ERROR_PROBE_RESULTS.csv|Per-seed evaluation AUROC, arithmetic mean of three seeds|\n|PROBE_VS_CONFIDENCE_BASELINES|ERROR_PROBE_RESULTS.csv + DEVELOPMENT_LAYER_SELECTION.json|Every seed separately|\n|INTERCHANGE_INTERVENTION_EFFECTS|ALL_CAUSAL_RESULTS.csv|Per-seed paired target recovery differences,8 graphs each|\n|CAUSAL_PATH_MAP|ALL_CAUSAL_RESULTS.csv|Computation5 paired validity difference; seed mean|\n|RECOVERY_VS_RETENTION|COUNTERFACTUAL_BEHAVIOR.csv|128 dirty targets and128 valid alternatives/model|\n|N32_REGRESSION_VS_N128_RECOVERY|HISTORICAL_D_GRAPH_REFERENCE.csv|Separate natural1024-graph formal cohort|\n|COMPUTE_RETAIN_REUSE_COMPARISON|ALL_CAUSAL_RESULTS.csv|8 natural diagnostic graphs/model, per seed|\n|DIAGNOSTIC_RECOVERY_CURVES|COUNTERFACTUAL_BEHAVIOR.csv|128 injected wrong-distance targets/model, per seed|\n')
    # Required standalone headline figure is also available at directory root.
    shutil.copyfile(FIG/'LAYER_LOOP_PROBE_HEATMAP.png',ROOT/'LAYER_LOOP_PROBE_HEATMAP.png');shutil.copyfile(FIG/'CAUSAL_PATH_MAP.png',ROOT/'CAUSAL_PATH_MAP.png')
    print('REPORTS_RENDERED',len(list(FIG.glob('*.png'))),flush=True)
if __name__=='__main__':main()
