"""Append concise numeric answers using only the untouched final evaluation."""
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
def frac(row):return f'{int(row.numerator)}/{int(row.denominator)}' if row.denominator else 'NA'
def main():
    d=pd.read_csv(ROOT/'CAUSAL_INTERVENTIONS.csv');d=d[d.split=='evaluation'];assert d.groupby(['group','seed','n']).ngroups==12
    def query(g,s,n,experiment,condition,intervention,metric,loop=12,scope=None,mode=None):
        mask=(d.group==g)&(d.seed==s)&(d.n==n)&(d.experiment==experiment)&(d.condition==condition)&(d.intervention==intervention)&(d.metric==metric)&(d.loop==loop)
        if scope is not None:mask&=d.scope==scope
        if mode is not None:mask&=d['mode']==mode
        return d[mask].iloc[0]
    paths=[];gate=[];alternative=[];parent_joint=[];negative_controls=[]
    for g in ['C','D']:
        for s in [42,1234,2025]:
            for n in [32,128]:
                row=dict(group=g,seed=s,n=n)
                for method,label in [('parent_only','Parent_only'),('hidden_only','Hidden_only'),('matched_parent_hidden','Both'),('parent_read_off','Read_off'),('edge_parent_off','Parent_bias_off'),('all_parent_off','All_Parent_off'),('available_feedback_off','All_feedback_off')]:row[label]=frac(query(g,s,n,'AB','invalid_distance',method,'target_valid',5))
                paths.append(row)
                for condition in ['alternative','invalid_distance']:
                    nr=dict(group=g,seed=s,n=n,condition=condition)
                    for method,label in [('parent_only','Parent_only'),('matched_parent_hidden','Matched_hidden'),('hidden_shuffled','Shuffled_hidden'),('hidden_equal_norm_random','Equal_norm_noise')]:
                        nr[label+'_valid5']=frac(query(g,s,n,'AB',condition,method,'target_valid',5))
                        nr[label+'_valid12']=frac(query(g,s,n,'AB',condition,method,'target_valid',12))
                    negative_controls.append(nr)
                rr=dict(group=g,seed=s,n=n)
                for policy,scope,label in [('update','all','Update'),('cache','graph','Cache'),('oracle','node','Oracle_node'),('oracle','graph','Oracle_graph'),('learned','node','Learned_node'),('learned','graph','Learned_graph')]:
                    rr[label]=frac(query(g,s,n,'C','natural',policy,'graph_fs',scope=scope,mode='normal' if policy=='update' else 'feedback'))
                gate.append(rr)
                ar=dict(group=g,seed=s,n=n)
                for policy,scope,label in [('update','all','Update'),('oracle','node','Oracle_node'),('learned','node','Learned_node')]:ar[label]=frac(query(g,s,n,'C','alternative',policy,'initial_identity_retention',scope=scope,mode='normal' if policy=='update' else 'feedback'))
                alternative.append(ar)
                for policy,scope in [('update','all'),('oracle','node'),('learned','node')]:
                    mode='normal' if policy=='update' else 'feedback';pr=dict(group=g,seed=s,n=n,policy=policy)
                    for metric in ['graph_parent_fs','graph_fs']:pr[metric]=frac(query(g,s,n,'C','natural',policy,metric,scope=scope,mode=mode))
                    for metric in ['node_parent_valid_fraction','node_valid_fraction']:pr[metric]=query(g,s,n,'C','natural',policy,metric,scope=scope,mode=mode).rate
                    parent_joint.append(pr)
    paths=pd.DataFrame(paths);gate=pd.DataFrame(gate);alternative=pd.DataFrame(alternative)
    negative_controls=pd.DataFrame(negative_controls)
    negative_controls.to_csv(ROOT/'NEGATIVE_CONTROL_OVERVIEW.csv',index=False)
    with (ROOT/'PARENT_CAUSAL_DEPENDENCE.md').open('a',encoding='utf-8') as f:
        f.write('\n## Hidden donor negative controls, final evaluation\n\n'+negative_controls.to_markdown(index=False)+'\n\nEvery fraction is actual joint-valid targets out of32. Parent is held at the same specified injected condition within each row; only the target Hidden donor/displacement changes. Equal-norm noise matches the matched donor displacement per graph; shuffled donors preserve neither graph identity nor displacement norm. These controls test donor specificity and generic perturbation explanations, without asserting an error code.\n')
    paths.to_csv(ROOT/'PATH_COUNT_OVERVIEW.csv',index=False);alternative.to_csv(ROOT/'ALTERNATIVE_GATE_IDENTITY_COUNTS.csv',index=False)
    parent_joint=pd.DataFrame(parent_joint);parent_joint.to_csv(ROOT/'GATE_PARENT_VS_JOINT_VALIDITY.csv',index=False)
    count_effects=[]
    for g in ['C','D']:
        for n in [32,128]:
            for policy,scope in [('oracle','node'),('oracle','graph'),('learned','node'),('learned','graph')]:
                effects=[]
                for s in [42,1234,2025]:effects.append(query(g,s,n,'C','natural',policy,'graph_fs',scope=scope,mode='feedback').rate-query(g,s,n,'C','natural','update','graph_fs',scope='all',mode='normal').rate)
                count_effects.append(dict(group=g,n=n,policy=policy,scope=scope,mean_graph_fs_gain=np.mean(effects),sample_sd=np.std(effects,ddof=1),seed42_gain=effects[0],seed1234_gain=effects[1],seed2025_gain=effects[2]))
    effects=pd.DataFrame(count_effects);effects.to_csv(ROOT/'NATURAL_GATE_SEED_EFFECTS.csv',index=False)
    with (ROOT/'PARENT_CAUSAL_DEPENDENCE.md').open('a',encoding='utf-8') as f:f.write('\n## Computation5 validity with wrong-distance donor, all seeds\n\n'+paths.to_markdown(index=False)+'\n\nHidden-only retains natural P0, so its initial correctness differs from Parent-only; this column is not a dirty-recovery rate. All other primary rows use the specified wrong-distance Parent. Path effects are paired to that same Parent-only state, not to a donor label.\n')
    with (ROOT/'ORACLE_VS_LEARNED_GATE.md').open('a',encoding='utf-8') as f:f.write('\n## Exact alternative Parent identity retained atLoop12\n\n'+alternative.to_markdown(index=False)+'\n\nThis is32-target exact-ID retention, separate from semantic retention and Graph FS. Node Oracle preserves an already valid alternative by its external rule; that effect is not evidence for native selective update.\n\n## Natural graph FS gains over Always Update\n\n'+effects.to_markdown(index=False,floatfmt='.4f')+'\n\nMean and sample SD are over3 training seeds, never pooled graph counts. Individual seed gains are also given.\n')
    with (ROOT/'ORACLE_VS_LEARNED_GATE.md').open('a',encoding='utf-8') as f:f.write('\n## Parent correctness versus joint Parent+Reach correctness\n\n'+parent_joint.to_markdown(index=False,floatfmt='.4f')+'\n\nGraph-parent FS requires all Parents legal; ordinary Graph Semantic FS additionally requires correct Reach. Node fractions are descriptive fractions over all nodes, whereas recovery/retention in the CSV condition on their own initially invalid/valid denominators. Parent-only caching does not guarantee Reach.\n')
    drows=gate[gate.group=='D'];oracle_good=[]
    for s in [42,1234,2025]:
        for n in [32,128]:oracle_good.append(query('D',s,n,'C','natural','oracle','graph_fs',scope='graph',mode='feedback').rate>=query('D',s,n,'C','natural','update','graph_fs',scope='all',mode='normal').rate)
    learned_bad=int((effects[effects.policy=='learned'][['seed42_gain','seed1234_gain','seed2025_gain']]<0).sum().sum())
    transitions=pd.read_csv(ROOT/'TRANSITION_COUNTS.csv')
    natural=transitions[(transitions.split=='evaluation')&(transitions.experiment=='C')&(transitions.condition=='natural')&(transitions.unit=='graph')&((transitions['mode']=='feedback')|(transitions.intervention=='update'))].copy()
    natural['initial_valid']=natural.VV+natural.VI
    natural['initial_invalid']=natural.IV+natural.II
    natural.to_csv(ROOT/'NATURAL_GRAPH_TRANSITIONS.csv',index=False)
    with (ROOT/'FINAL_MECHANISM_CONCLUSION.md').open('a',encoding='utf-8') as f:
        f.write('\n## 独立评价中的具体诊断结果\n\n'+drows.to_markdown(index=False)+'\n\n上表是D组自然继续的整图成功数/32，缓存均为真正反馈缓存。Oracle graph在'+str(sum(oracle_good))+'/6个Seed×规模设置中不低于Always Update。是否改善n32并保留n128恢复，需逐行对照，不能把Always Cache的保留等同于Oracle选择。\n\n')
        f.write('Learned Gate的结果在各Seed与节点/整图作用范围间存在差异；全体24个组别×规模×Seed×缓存范围比较中，有'+str(learned_bad)+'个自然整图FS低于Always Update。它是外部分类器，其成功也只能证明外部可观测特征能帮助控制更新，不能证明Backbone具有同样的检测机制。\n\n')
        f.write('路径上的具体结果（错误距离Parent供体，第5轮实际目标合法数/32）：\n\n'+paths.to_markdown(index=False)+'\n\n不能将Hidden-only中的自然合法Parent误当成错误Parent被修复。直接Parent偏置消融可能同时帮助错误修改、破坏合法替代Parent的身份保持；这是一种可由无条件旧答案偏好解释的机制，尚未隔离语义正确性变量。\n')
    with (ROOT/'FINAL_MECHANISM_CONCLUSION.md').open('a',encoding='utf-8') as f:
        cols=['seed','n','intervention','scope','initial_valid','initial_invalid','IV','VV','VI','II']
        f.write('\n## D组自然继续的实际状态转移\n\n'+natural[natural.group=='D'][cols].to_markdown(index=False)+'\n\n')
        f.write('本轮n128诊断图中，seed1234和2025在Loop4已全部正确，因此它们的自然错误恢复分母为0、恢复率为NA，不能记作100%恢复。seed42才提供了自然错误恢复样本；三个Seed的人工注入恢复另按各自合格目标统计。上述结论限于独立32图诊断集，不能代替原正式1024图测试的分布与结果。\n')
    behavior=pd.read_csv(ROOT/'BEHAVIOR_COUNT_OVERVIEW.csv')
    dd=behavior[behavior.group=='D']
    with (ROOT/'ERROR_CONDITIONAL_UPDATE.md').open('a',encoding='utf-8') as f:
        f.write('\n## Legal alternatives are often overwritten\n\n'+dd[['seed','n','canonical_change5','alternative_change5','wrong_distance_change5','alternative_semantic_retention12','alternative_identity_retention12']].to_markdown(index=False)+'\n\nIn D, wrong-distance Parents change at Loop5 in32/32 paired targets for every seed and size. However, alternative-valid Parents also change much more often than canonical-valid ones. At n128, alternative semantic validity survives atLoop12 in32/32 targets per seed, while exact alternative identity survives only1/32,7/32,7/32 (seed42,1234,2025). This supports state-dependent updating with answer-identity preferences; it does not establish a rule that simply retains any semantically correct previous Parent.\n')
    print('FINAL_NUMERIC_SUMMARY_WRITTEN',flush=True)
if __name__=='__main__':main()
