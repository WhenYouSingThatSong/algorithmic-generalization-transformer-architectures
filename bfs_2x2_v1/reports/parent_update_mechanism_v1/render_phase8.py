import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent;FIG=ROOT/'figures';FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':170})
COLORS=['#176b91','#c26a20','#8057a0'];SEEDS=[42,1234,2025];COHORTS=[(g,n) for g in ['C','D'] for n in [32,128]]
def save(fig,name):fig.savefig(FIG/name,bbox_inches='tight');plt.close(fig)
def table(d):return d.to_markdown(index=False,floatfmt='.4f')
def put(name,text):(ROOT/name).write_text(text,encoding='utf-8')
def fraction(r):return f'{int(r.numerator)}/{int(r.denominator)}' if r.denominator else 'NA (0 eligible)'
def main():
    allrows=pd.read_csv(ROOT/'CAUSAL_INTERVENTIONS.csv');df=allrows[allrows.split=='evaluation'];ab=df[df.experiment=='AB'];cg=df[df.experiment=='C'];pair=pd.read_csv(ROOT/'PARENT_PAIR_EFFECTS.csv');pair=pair[pair.split=='evaluation'];gate=pd.read_csv(ROOT/'LEARNED_GATE_AUDIT.csv');inter=pd.read_csv(ROOT/'CORRECTNESS_PATH_INTERACTIONS.csv');inter=inter[inter.split=='evaluation']
    assert df.groupby(['group','seed','n']).ngroups==12
    # A: target-level input dependence in next computation, each seed separately.
    methods=['parent_only','hidden_only','matched_parent_hidden','parent_read_off','edge_parent_off','all_parent_off','available_feedback_off']
    fig,axs=plt.subplots(2,2,figsize=(12,8),sharex=True)
    for ax,(g,n) in zip(axs.flat,COHORTS):
        z=ab[(ab.group==g)&(ab.n==n)&(ab.condition=='invalid_distance')&(ab.loop==5)&(ab.metric=='target_valid')]
        for si,s in enumerate(SEEDS):ax.plot(range(len(methods)),[100*z[(z.seed==s)&(z.intervention==m)].rate.iloc[0] for m in methods],'o-',color=COLORS[si],label=str(s))
        ax.set_xticks(range(len(methods)),['Parent','Hidden','Both','Read off','Bias off','All P off','Feedback off'],rotation=30,ha='right');ax.set(title=f'{g}, n{n}; wrong-distance donor',ylabel='Actual target validity at Loop5 (%)',ylim=(-4,104));ax.legend(title='Seed')
    fig.suptitle('Factor replacements and path ablations; hidden-only recipient retains natural Parent',fontsize=12);fig.tight_layout();save(fig,'PARENT_HIDDEN_PATH_EFFECTS.png')
    # B: semantic retention does not imply pointer identity retention.
    fig,axs=plt.subplots(2,2,figsize=(12,8),sharey=True)
    conds=['canonical','alternative','invalid_distance','invalid_nonedge']
    for ax,(g,n) in zip(axs.flat,COHORTS):
        z=ab[(ab.group==g)&(ab.n==n)&(ab.intervention=='parent_only')&(ab.loop==5)&(ab.metric=='parent_changed')]
        for si,s in enumerate(SEEDS):ax.plot(range(4),[100*z[(z.seed==s)&(z.condition==c)].rate.iloc[0] for c in conds],'o-',color=COLORS[si],label=str(s))
        ax.set_xticks(range(4),['Canonical valid','Alternative valid','Wrong distance','Non-edge'],rotation=20,ha='right');ax.set(title=f'{g}, n{n}; 32 paired graphs/seed',ylabel='Parent change at Loop5 (%)',ylim=(-4,104));ax.legend(title='Seed')
    fig.tight_layout();save(fig,'CORRECTNESS_CONDITIONAL_UPDATES.png')
    # C: exact scope and feedback behavior displayed, natural only.
    policies=[('update','all'),('cache','graph'),('oracle','node'),('oracle','graph'),('learned','node'),('learned','graph')]
    labels=['Update','Cache all','Oracle node','Oracle graph','Learned node','Learned graph']
    for mode in ['feedback','readout']:
        fig,axs=plt.subplots(2,2,figsize=(12,8),sharey=True)
        for ax,(g,n) in zip(axs.flat,COHORTS):
            z=cg[(cg.group==g)&(cg.n==n)&(cg.condition=='natural')&(cg.loop==12)&(cg.metric=='graph_fs')]
            for si,s in enumerate(SEEDS):
                vals=[]
                for policy,scope in policies:
                    q=z[(z.seed==s)&(z.intervention==policy)&(z.scope==scope)&(z['mode']==('normal' if policy=='update' else mode))];vals.append(100*q.rate.iloc[0])
                ax.plot(range(len(policies)),vals,'o-',color=COLORS[si],label=str(s))
            ax.set_xticks(range(len(policies)),labels,rotation=25,ha='right');ax.set(title=f'{g}, n{n}; natural continuation',ylabel='Loop12 Graph Semantic FS (%)',ylim=(-4,104));ax.legend(title='Seed')
        fig.suptitle(f'External Parent cache: {mode}; Reach and hidden continue',fontsize=12);fig.tight_layout();save(fig,f'ORACLE_LEARNED_{mode.upper()}.png')
    # C: graph recovery/regression natural, explicit conditional denominators in CSV.
    fig,axs=plt.subplots(1,2,figsize=(13,5))
    for ax,(metric,title) in zip(axs,[('graph_regression','n32: initially correct graphs that regress'),('graph_recovery','n128: initially incorrect graphs that recover')]):
        n=32 if metric=='graph_regression' else 128;z=cg[(cg.group=='D')&(cg.n==n)&(cg.condition=='natural')&(cg.loop==12)&(cg.metric==metric)]
        for si,s in enumerate(SEEDS):
            vals=[]
            for policy,scope in policies:
                q=z[(z.seed==s)&(z.intervention==policy)&(z.scope==scope)&(z['mode']==('normal' if policy=='update' else 'feedback'))];vals.append(100*q.rate.iloc[0])
            ax.plot(range(len(policies)),vals,'o-',color=COLORS[si],label=str(s))
        ax.set_xticks(range(len(policies)),labels,rotation=30,ha='right');ax.set(title=title,ylabel='Conditional rate (%); undefined denominators omitted',ylim=(-4,104));ax.legend(title='Seed')
    fig.tight_layout();save(fig,'D_RECOVERY_REGRESSION_CONFLICT.png')
    # B interaction, size/seed separately retained in CSV; display seed means.
    names=['parent_read_off','edge_parent_off','all_parent_off','available_feedback_off','matched_parent_hidden'];mat=np.array([[100*inter[(inter.group==g)&(inter.n==n)&(inter.loop==5)&(inter.metric=='parent_changed')&(inter.intervention==name)&(inter.reference_condition=='alternative')&(inter.comparison_condition=='invalid_distance')].interaction.mean() for g,n in COHORTS] for name in names])
    fig,ax=plt.subplots(figsize=(8,5));lim=max(1,float(abs(mat).max()));im=ax.imshow(mat,cmap='RdBu',vmin=-lim,vmax=lim);ax.set_xticks(range(4),[f'{g}, n{n}' for g,n in COHORTS]);ax.set_yticks(range(5),names)
    for i in range(5):
        for j in range(4):ax.text(j,i,f'{mat[i,j]:+.1f}',ha='center',va='center',color='white' if abs(mat[i,j])>.65*lim else 'black')
    ax.set_title('Dirty−valid difference in path effects on Parent change\nMean across 3 seeds; pp; behavioral interaction');fig.colorbar(im,ax=ax);fig.tight_layout();save(fig,'PATH_CORRECTNESS_INTERACTIONS.png')

    # Human-readable endpoint fractions for all trained seeds.
    behavior=[]
    for g in ['C','D']:
        for s in SEEDS:
            for n in [32,128]:
                row=dict(group=g,seed=s,n=n)
                for cond,metric,label,loop in [('canonical','parent_changed','canonical_change5',5),('alternative','parent_changed','alternative_change5',5),('invalid_distance','parent_changed','wrong_distance_change5',5),('invalid_nonedge','parent_changed','nonedge_change5',5),('alternative','target_retention','alternative_semantic_retention12',12),('alternative','initial_identity_retention','alternative_identity_retention12',12),('invalid_distance','target_recovery','wrong_distance_recovery12',12)]:
                    x=ab[(ab.group==g)&(ab.seed==s)&(ab.n==n)&(ab.intervention=='parent_only')&(ab.condition==cond)&(ab.metric==metric)&(ab.loop==loop)].iloc[0];row[label]=fraction(x)
                behavior.append(row)
    behavior=pd.DataFrame(behavior);behavior.to_csv(ROOT/'BEHAVIOR_COUNT_OVERVIEW.csv',index=False)
    gatesummary=[]
    for mode in ['feedback','readout']:
        for g in ['C','D']:
            for s in SEEDS:
                for n in [32,128]:
                    row=dict(mode=mode,group=g,seed=s,n=n)
                    for (policy,scope),label in zip(policies,labels):
                        x=cg[(cg.group==g)&(cg.seed==s)&(cg.n==n)&(cg.condition=='natural')&(cg.intervention==policy)&(cg.scope==scope)&(cg['mode']==('normal' if policy=='update' else mode))&(cg.loop==12)&(cg.metric=='graph_fs')].iloc[0];row[label]=fraction(x)
                    gatesummary.append(row)
    gs=pd.DataFrame(gatesummary);gs.to_csv(ROOT/'GATE_COUNT_OVERVIEW.csv',index=False)
    # Quantitative dependence and negative controls.
    corepairs=pair[pair.condition_a.eq('alternative')&pair.condition_b.eq('invalid_distance')]
    active=int((corepairs.mean_abs_logit_difference>1e-5).sum())
    put('PARENT_CAUSAL_DEPENDENCE.md','# Parent causal dependence\n\n'+f'Final evaluation: all six frozen C/D models, n32/n128,32 graph families per model/size. Parent-only alternative-valid versus wrong-distance replacement changes next-loop target logits in {active}/12 settings (mean absolute difference>1e-5). These same-graph interventions hold Hidden, Reach, source and adjacency fixed.\n\n'+table(corepairs[['group','seed','n','mean_abs_logit_difference','next_parent_differs','graphs']])+'''

Normal feedback in ExperimentA is the common P0/H0 state with target Reach=1 for matching; it is a Reach-matched reference, not necessarily the untouched natural state. The untouched normal rollout is separately saved as ExperimentC condition=natural/policy=update and raw/*_baseline.npz condition0. Parent-only installs Pc but retains H0 and the identical matched Reach. Hidden-only retains P0 but installs Hc, a donor hidden produced by the same graph's computation4 after a condition-specific state3 Parent replacement and common target Reach=1. Matched replacement installs both Pc and Hc. **Hc is not a validated error representation and is not guaranteed to encode/support Pc**; compared with H0 it may include effects of the history's Reach matching as well as Parent replacement. Raw donor Parent IDs and perturbation norms are saved. Hidden-only recipient validity is measured from its actual P0, not borrowed from donor labels.

Parent has three explicit paths: diagonal into node/base/neighbors, p@base, and direct edge_bias. Parent Read ablation zeros the target p@base vector. Edge-parent ablation removes the direct Parent bias globally. All-parent ablation removes all three explicit Parent inputs globally. The diagonal branch is included in this joint ablation but is not separately isolated; its independent contribution is not measured. Available-feedback ablation additionally removes all hidden and both Reach input routes for computation5 only. Every ablation preserves adjacency, real graph degree, source and position. Static graph damage is therefore not used to claim Parent dependence. Global and target-only ablations have different scopes; their magnitudes are not directly comparable.

Read-only Hook and sham Hidden replacement match unmodified forward. All-parent and available-feedback ablations erase the computation5 Parent-condition logit difference on the same graph (validation tolerance1e-5). This does not erase historical Parent information encoded in Hidden under the all-parent-only ablation. Available-feedback is a joint P/Hidden/Reach intervention; its effect cannot be uniquely assigned to Hidden or Reach. Computation6–12 resumes ordinary feedback. Strong losses from zero replacements may reflect distribution shift, and do not establish correctness-specific processing.

Negative controls include valid↔valid and invalid↔invalid conditions, shuffled graph donors, equal-norm Hidden noise, identity sham and unchanged static graph tensors. Full results, all recipient states, target logits and donor identities are retained in raw/*_AB.npz. No global Error Vector, low-dimensional alignment or backbone update was trained.
''')
    put('ERROR_CONDITIONAL_UPDATE.md','# Error-conditional updating\n\n'+table(behavior)+'''

All fractions use32 paired targets, except genuinely zero-eligible conditions recorded NA in the full CSV. Parent-change is an exact pointer change; semantic retention means the pointer remains a legal shortest-path Parent, possibly a different one. Counts for target joint validity, local Parent validity, strict Parent chain, all nodes and Graph Semantic FS use separate denominators.

CORRECTNESS_PATH_INTERACTIONS.csv measures [dirty(path)−dirty(Parent-only)]−[valid(path)−valid(Parent-only)] per model/seed/size/loop. Both canonical and alternative valid controls, both invalid types, same-ID graph counterfactual and placebo are included. A nonzero interaction is a conditional behavioral effect, not automatically a semantic-error variable: correctness changes along with Parent identity or graph structure.

Within each same-graph family the source, target, target depth/degree, Reach, loop and probability spectrum are fixed. Parent identity/degree can differ. MATCHED_STRATA.csv retains degree, depth and actual perturbation-norm strata. Same-ID counterfactual removes only the alternative↔target edge, preserves every BFS distance, and is paired with an equal-edit-count placebo removing another target edge. Original and placebo keep the same Parent valid; counterfactual makes it invalid. Degree changes and edited-neighbor identity remain a confound. This complementary design does not make correctness independently manipulable while keeping graph+source+Parent ID fixed.

Sample SD in SEED_COMPARISON.csv uses three separate training seeds. Graph-paired bootstrap intervals condition on one model; graph samples do not constitute extra training repeats. Results are limited to32 final graph families/size and this dense-graph distribution. No test data selected intervention, threshold or subgroup cutpoint; strata use within-cohort covariate medians solely for descriptive reporting.
''')
    put('ORACLE_VS_LEARNED_GATE.md','# Oracle versus learned external caching\n\n'+table(gs)+'''

These are natural-continuation **Graph Semantic FS counts out of32**, not target recovery percentages. All four injected starts are separately available in CAUSAL_INTERVENTIONS.csv and RECOVERY_RETENTION.csv. Natural and injected denominators are never pooled.

Always Update accepts every new Parent prediction. Always Cache keeps the prior Parent probability rows fromLoop4. Node Oracle caches each currently BFS-valid Parent row; Graph Oracle caches all rows only if all current Parents are valid. Neither oracle inserts a correct answer. Both use true semantic labels and are explicitly external oracle diagnostics, not native model detection. Their performance is an ideal-correctness-decision baseline, not a guaranteed optimum for the coupled dynamical system or Reach.

Learned Gate is a fixed logistic readout of observable adjacency/source/degree and state confidence/Reach/change/loop features. It does not receive true BFS distance, validity or target labels at deployment, and does not read Hidden or learn a global Error Vector. Supervised fit uses64 independent graph families/size; development uses32 other graph families. The frozen threshold is the smallest prespecified value whose empirical false caching among invalid development nodes is≤1%;1.01 disables caching when none qualifies. Closed-loop validation can still fail under distribution shift. Graph scope requires every node score above threshold. No evaluation tuning occurred.

In feedback mode the cached Parent is fed into the next computation; in readout mode internal Parent/Reach/Hidden continue their unmodified rollout and only the reported Parent is cached. Reach and hidden are never frozen by these gates. Readout-mode logits exactly match Always Update. All models still execute every forward computation: these policies do not demonstrate compute skipping. Node/graph describes the selection unit, not an assertion of model-native gating.

Gate development audit:

'''+table(gate[['group','seed','n','threshold','pilot_invalid','pilot_false_cache','pilot_valid','pilot_valid_cache','pilot_auc']])+'''

LEARNED_GATE_AUDIT.csv also gives graph-clustered uncertainty. These intervals condition on the selected threshold and do not certify a deployment false-cache bound. GATE_DEPLOYMENT_AUDIT.csv counts truly valid and invalid rows cached during actual pilot/evaluation rollouts; GATE_DEPTH_AUDIT.csv separates node depths. Unfavorable learned-gate results and fallback-disabled gates are preserved.

This dense ER graph family makes simple local structural cues informative. All n128 selected targets have depth2; n32 final targets include24 atdepth2 and8 atdepth3 (development30/2). These are fixed random-split outcomes, not posthoc sample selection. LEARNED_GATE_FEATURES.csv exposes fitted coefficients; node/parent adjacency to source can carry much of the predictive signal. Learned-gate success here is not evidence of hidden error detection or generalization to long sparse graphs. No threshold was revised after inspecting the final covariate distribution.
''')
    # Final answers grounded in complete final cohort, without claiming an identified detector.
    answers='''# Phase8：Parent Correctness 与状态更新的因果机制结论

本轮实际完成4L384 C/D × 三Seed × n32/n128。每个规模64张拟合图、32张小试/开发图、32张最终评价图，图族严格隔离且排除了旧实验图。全部Backbone冻结。先完成小试和数值审计，再冻结协议、Gate参数与阈值，最后运行未使用过的评价图。没有DAS、Steering或全局Error Vector搜索。

## 1. 旧Parent是否因果影响下一轮计算？

'''+f'**是，在本轮已测条件下有直接证据。** 同图同节点、固定Hidden/Reach/静态图，只替换Parent，alternative-valid与wrong-distance在{active}/12个模型×规模组合中改变下一轮logits。精确数值和离散输出变化见下表；logit变化不等于一定改变最终argmax。\n\n'+table(corepairs[['group','seed','n','mean_abs_logit_difference','next_parent_differs','graphs']])+'''

## 2. 影响是否依赖旧Parent语义正确性？

可以测到不同正确性条件下的更新差异与路径交互，但**尚不能把差异唯一归因于模型主动判断了语义正确性**。同图换Parent必然改变身份；保持Parent ID而改变合法性则必须改变图结构。两种互补设计和placebo都已执行，仍不能消除全部身份、答案偏好与结构混杂。合法替代Parent是否被保留，是比只看最终正确率更严格的检查。

'''+table(behavior)+'''

## 3. 哪些内部路径参与？

Parent diagonal→base/neighbors、p@base和直接edge_bias都是已审计的显式入口。分别关闭Parent Read和直接Parent bias，以及关闭全部Parent入口/全部可用反馈，检验了它们的作用。diagonal只包括在联合消融中，本轮未单独识别其贡献。全部Parent入口关闭后，同图不同注入Parent在计算5的logits相同。Hidden-only、Parent-only及联合替换分开报告；Hidden donor包含历史与答案等混合信息，不能称为错误信号。所有路径消融保留真实静态图。

## 4. 现象仍能否由持续重算解释？

**可以，持续重算加状态依赖仍是可行解释。** 每轮仍计算所有节点，没有原生Keep/Update Gate。正确/错误状态具有不同更新率，并不足以排除直接Parent偏置、图驱动重算和一般状态扰动。Parent具有因果影响并不要求模型先产生“我错了”的判断。本轮未识别出可与身份/答案内容分离的错误检测变量。

## 5. 理想错误判断能否缓解Recovery与Regression冲突？

Oracle Gate显式使用真实合法性，在保持当前合法Parent与继续更新不合法Parent之间做外部选择。实际效果如下，不能把Oracle收益归属于原生模型；也不能假设其对Reach或全图动力学保证最优。Learned Gate是否接近Oracle必须看同一组评价计数及实际误缓存率。

'''+table(gs[gs['mode']=='feedback'])+'''

读出缓存的完整对照另见ORACLE_VS_LEARNED_GATE.md。Always Cache可能保护n32的已完成答案，也可能锁住n128早期错误；选择性缓存是否同时保留恢复收益由上述计数决定。表中所有32均为图数，节点计数和目标注入恢复另有独立分母，禁止混读。

## 结论边界

本轮建立的是旧状态因果依赖、正确性条件下的更新行为，以及外部理想/学习判断的诊断效果。**这些证据不等于发现模型原生主动错误检测机制。** 不将负结果改成零分母成功，不挑最佳Seed，不因为收益小而调评价标准。零替换的分布偏移、Hidden donor答案运输、图反事实结构变化及小样本限制全部保留。所有原始logits、状态轨迹、实际整数分母和每Seed结果均可追溯。
'''
    put('FINAL_MECHANISM_CONCLUSION.md',answers)
    put('REPRODUCE.md','''# Reproduction

All files are under bfs_2x2_v1/reports/parent_update_mechanism_v1. The original repo/checkpoints and error_mechanism_v1 are read-only. New causal_runtime.py is a copy of the previously numerically verified runtime; phase8_runtime.py extends path masks without altering static graph channels. See PROTOCOL.md for exact tensors, donor timing, gate features and statistical units.

1. `python make_pairs.py` uses archived historical graph hashes and the previous STATE_PAIRS_MANIFEST.csv solely for duplicate exclusion. `python validate_dataset.py` independently verifies shortest paths. Regenerate into a fresh copied directory for replication.
2. On the remote repository, use `/data/cuiyuehan/conda/envs/clrs-new/bin/python -I -B -u run_phase8.py --stage pilot --seed 42`. Repeat seeds1234/2025. Each worker uses2 CPU threads. Outputs are atomically saved per cohort; DONE files include model tensor digests and Hook checks.
3. Inspect all pilot outputs and run analyze_phase8.py/audit_gates.py. Lock PROTOCOL_FREEZE.json, including protocol/code/gate/data hashes. Only then run run_phase8.py --stage evaluation --seed 42/1234/2025. Final data must not influence protocol or gate thresholds.
4. `python analyze_phase8.py`; `python interaction_uncertainty.py`; `python audit_gates.py`; `python verify_phase8.py`; `python render_phase8.py`; `python summarize_final_evidence.py`; `python package_phase8.py`. Analysis runs on a workstation with numpy/pandas/scipy/sklearn/matplotlib.

raw/*_AB.npz and *_C.npz contain metadata mapping case indices, graph_index, all decoded node Parent/Reach/local/joint validity trajectories4–12, target chain/Graph FS and target Parent logits5–12. CSV source and raw_case map directly to those NPZs. STATE_PAIRS_MANIFEST.csv maps graph IDs and hashes to data/*.npz. Source size/seed/condition/loop are never pooled silently. Learned gate JSON records fit scaler, coefficients, frozen threshold and complete candidate-threshold audit. Oracle gate flags are explicit. Baseline state probability arrays support readout-only recomputation without repeating neural inference.

Metrics: target_recovery and target_retention condition on actual state4 joint validity; parent_recovery/retention/regression use local Parent validity only, and graph_parent_fs requires all Parents valid without including Reach. Ordinary Graph Semantic FS requires all node joint validities. IV/VI per-loop condition on state at the preceding loop. Parent-change compares successive decoded IDs; identity retention compares with the injected/natural state4 ID. Node rates divide by eligible nodes, not graphs. The strict target chain requires validity along the path. Raw counts and zero-denominator NA are retained. Paired differences are NA when reference/intervention eligibility masks differ; unconditional metrics remain comparable. Bootstrap units are graph families; seed SD uses ddof1.

GPU was not used, and DFS files/processes were not changed. No backbone optimizer, backward pass or weight update occurs. Only a small external logistic gate is fitted.
''')
    put('FIGURE_SOURCES.md','# Figure sources\n\nPARENT_HIDDEN_PATH_EFFECTS and CORRECTNESS_CONDITIONAL_UPDATES use evaluation ExperimentAB rows atLoop5 from CAUSAL_INTERVENTIONS.csv. ORACLE_LEARNED_FEEDBACK/READOUT use natural ExperimentC graph_fs atLoop12. D_RECOVERY_REGRESSION_CONFLICT uses natural ExperimentC graph-conditional rates and leaves undefined denominators blank. PATH_CORRECTNESS_INTERACTIONS uses evaluationLoop5 parent_changed rows from CORRECTNESS_PATH_INTERACTIONS.csv, with per-seed interactions averaged across3 seeds. Every plotted result has an explicit per-seed source row.\n')
    print('RENDERED',len(list(FIG.glob('*.png'))),'figures',flush=True)
if __name__=='__main__':main()
