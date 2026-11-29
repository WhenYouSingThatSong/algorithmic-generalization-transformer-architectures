"""Post-evaluation interpretation, paired controls and immutable-weight checks.

This never changes steering choices or reruns a model on evaluation graphs.
"""
import csv
import hashlib
import json
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

ROOT=Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/algorithmic-generalization-transformer-architectures/reports/bfs_steering_v1')
CONDITIONS=['canonical','alternative','invalid','pending']
CACHE={}
OUTPUTS={}


def content(path):return CACHE[path].decode('utf-8')
def read(name):return list(csv.DictReader(io.StringIO(content(ROOT/name))))
def load_arrays(path):return np.load(io.BytesIO(CACHE[path]),allow_pickle=False)
def p(x):return 'NA' if x is None or x == 'NA' else f'{100*float(x):.2f}%'
def pp(x):return f'{100*float(x):+.2f} pp'
def interval(a,b):
    d=np.asarray(a,float)-np.asarray(b,float)
    rng=np.random.default_rng(20261127)
    boot=d[rng.integers(0,len(d),(1000,len(d)))].mean(1)
    return float(d.mean()),float(np.quantile(boot,.025)),float(np.quantile(boot,.975))


def write(name,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
    w.writerows({k:('NA' if v is None else v) for k,v in r.items()} for r in rows)
    OUTPUTS[ROOT/name]=f.getvalue().encode('utf-8')


def main():
    paths=[p for p in ROOT.iterdir() if p.is_file() and p.suffix in ('.py','.md','.csv','.json','.png') and p.name!='DELIVERABLE_SHA256.json']
    paths += [ROOT/f'4L384_{g}_seed42'/name for g in 'DABC' for name in ['FROZEN_SELECTION.json','ACTIVATION_AUDIT.json','development_activations.npz','held_out_activations.npz','per_graph_metrics.npz']]
    with ThreadPoolExecutor(max_workers=8) as pool:
        CACHE.update(zip(paths,pool.map(lambda p:p.read_bytes(),paths)))
    print('FINALIZER_INPUT_SNAPSHOT_READY',len(CACHE),flush=True)
    status=json.loads(content(ROOT/'STEERING_STATUS.json'))
    if status['status']!='complete':raise RuntimeError('Final report requires all four planned pilot models')
    controls=read('STEERING_CONTROLS.csv');results=read('STEERING_RESULTS.csv');probes=read('STEERING_PROBES.csv')
    controls=[r for r in controls if r['subset'] in ('dirty','clean')]
    manifest=json.loads(content(ROOT/'STEERING_SPLIT_MANIFEST.json'))
    hashes=[m['graph_sha256'] for split in ('fit','selection','evaluation') for m in manifest[split]]
    assert len(hashes)==len(set(hashes))==224
    rows=[];nuisance=[];summaries=[];natural=[];audit_checks=[];extra_controls=[];direction_checks=[]
    text=['## 实际结果与研究判断','',
          '以下分析只读取已冻结评价输出，没有重新选层、方向或alpha。置信区间按图配对bootstrap，是探索性未校正区间；不是跨训练seed的置信区间。',
          '', '### 1. 可以预测构造状态，但输入位本身已经足以分类','',
          '|模型|选定方向|位置|alpha|开发推荐alpha|held-out BA|去掉Pending后的BA|替代合法vs非法BA|同分候选位置数|',
          '|---|---|---|---:|---:|---:|---:|---:|---:|']
    activations=[]
    for group in 'DABC':
        model=f'4L384_{group}_seed42';d=ROOT/model
        s=json.loads(content(d/'FROZEN_SELECTION.json'))
        a=json.loads(content(d/'ACTIVATION_AUDIT.json'))
        assert a['weight_sha256_before']==a['weight_sha256_after'] and a['checkpoint_unchanged']
        finite=True;activation_arrays=0
        for file in ['development_activations.npz','held_out_activations.npz']:
            with load_arrays(d/file) as z:
                for k in z.files:
                    finite=finite and bool(np.isfinite(z[k]).all());activation_arrays+=1
        assert finite
        with load_arrays(d/'development_activations.npz') as archive:
            x=archive[f"fit/{s['site']}/{s['loop']}"]
            y=archive[f"fit_labels/{s['loop']}"].reshape(4,-1)
        rng=np.random.default_rng(20261127);shuffled=y.copy()
        for i in range(y.shape[1]):shuffled[:,i]=rng.permutation(y[:,i])
        flat=shuffled.ravel();vec=x[flat].mean(0)-x[~flat].mean(0);vec/=np.linalg.norm(vec)
        selected_direction=np.asarray(s['direction'])
        direction_checks.append(dict(model=model,control='shuffled_labels',cosine_with_selected=float(vec@selected_direction),l2_norm=float(np.linalg.norm(vec))))
        for k in range(3):
            vec=rng.normal(size=len(selected_direction));vec/=np.linalg.norm(vec)
            direction_checks.append(dict(model=model,control=f'random_{k}',cosine_with_selected=float(vec@selected_direction),l2_norm=float(np.linalg.norm(vec))))
        audit_checks.append(dict(model=model,frozen_weights_unchanged=True,all_saved_activations_finite=True,
                                 activation_arrays=activation_arrays,hidden_loop5_difference=a['hidden_loop5_pair_difference']))
        for site,shape in a['activation_shapes'].items():
            activations.append(dict(model=model,site=site,shape=str(shape),node_axis=1,
                                    intervention='target node only',first_affected_computation=6 if site=='hidden_feedback' else 5))
        selected=[r for r in probes if r['model']==model and r['split']=='held_out_evaluation' and r['method']==s['method'] and r['site']==s['site'] and int(r['loop'])==s['loop']]
        by={r['stratum']:r['balanced_accuracy'] for r in selected}
        ties=[r for r in probes if r['model']==model and r['split']=='development_selection' and r['stratum']=='all' and r['method']==s['method'] and r['balanced_accuracy']!='NA' and abs(float(r['balanced_accuracy'])-s['selection_ba'])<1e-10]
        text.append(f"|{model}|{s['method']}|{s['site']}@{s['loop']}|{s['alpha']}|{s['policy_alpha']}|{p(by['all'])}|{p(by['without_pending'])}|{p(by['alternative_vs_invalid'])}|{len(ties)}|")
        with load_arrays(d/'per_graph_metrics.npz') as z:
            g=len(manifest['evaluation'])
            target={c:z[c+'/target_valid'] for c in ('no_steering','positive','negative','random_0','random_1','random_2','shuffled_labels','matched_canonical_patch')}
            y=target['no_steering'][0]
            self_pointer=np.repeat([False,False,True,True],g)
            reach=np.repeat([True,True,True,False],g)
            pred=(~self_pointer)&reach
            ba=.5*(pred[y].mean()+(~pred[~y]).mean())
            nuisance.append(dict(model=model,computation_loop=5,observations=len(y),graphs=g,
                                 classifier='reachable target: parent_not_self AND reach_bit',balanced_accuracy=float(ba),
                                 note='deterministic injection-state baseline, not a deployable general BFS correctness verifier'))
            for split_name,inds in [('dirty',np.arange(2*g,4*g)),('clean',np.arange(2*g))]:
                pos=target['positive'][1:,inds].reshape(8,2,g).mean((0,1))
                for other in ('no_steering','negative','random_0','random_1','random_2','shuffled_labels','matched_canonical_patch'):
                    ctrl=target[other][1:,inds].reshape(8,2,g).mean((0,1))
                    diff,lo,hi=interval(pos,ctrl)
                    rows.append(dict(model=model,subset=split_name,contrast='positive-minus-'+other,
                                     metric='mean_target_validity_loop5_to12',graphs=g,difference=diff,ci_low=lo,ci_high=hi))
            donor_valid=int(target['no_steering'][s['loop']-5,:g].sum())
            for c in target:
                for ci,cond in enumerate(CONDITIONS):
                    sl=slice(ci*g,(ci+1)*g)
                    endpoint=target[c][-1,sl];base_endpoint=target['no_steering'][-1,sl]
                    auc=target[c][1:,sl].mean(0);base_auc=target['no_steering'][1:,sl].mean(0)
                    diff,lo,hi=interval(endpoint,base_endpoint);da,la,ha=interval(auc,base_auc)
                    extra_controls.append(dict(model=model,group=group,seed=42,n=128,control=c,subset=cond,graphs=g,
                          endpoint=float(endpoint.mean()),baseline_endpoint=float(base_endpoint.mean()),difference=diff,ci_low=lo,ci_high=hi,
                          curve_mean=float(auc.mean()),curve_difference=da,curve_ci_low=la,curve_ci_high=ha,
                          method=s['method'],site=s['site'],loop=s['loop'],alpha=s['alpha'],policy_alpha=s['policy_alpha'],
                          development_beneficial=s['development_beneficial'],oracle_assisted=c=='matched_canonical_patch',
                          patch_donor_valid_at_intervention=donor_valid if c=='matched_canonical_patch' else None,
                          patch_donor_denominator=g if c=='matched_canonical_patch' else None))
            natural.append(dict(model=model,graphs=g,target_valid_loop4=float(z['natural/target_valid'][0].mean()),
                                target_valid_loop12=float(z['natural/target_valid'][-1].mean()),
                                graph_fs_loop4=float(z['natural/graph_semantic_fs'][0].mean()),graph_fs_loop12=float(z['natural/graph_semantic_fs'][-1].mean())))
            dirty=np.arange(2*g,4*g);clean=np.arange(2*g)
            summary=dict(model=model,dirty_endpoint_baseline=float(target['no_steering'][-1,dirty].mean()),
                         dirty_endpoint_positive=float(target['positive'][-1,dirty].mean()),
                         clean_endpoint_baseline=float(target['no_steering'][-1,clean].mean()),
                         clean_endpoint_positive=float(target['positive'][-1,clean].mean()),
                         graph_fs_dirty_baseline=float(z['no_steering/graph_semantic_fs'][-1,dirty].mean()),
                         graph_fs_dirty_positive=float(z['positive/graph_semantic_fs'][-1,dirty].mean()),
                         alternative_unchanged_baseline=float(z['no_steering/alternative_unchanged'][-1,g:2*g].mean()),
                         alternative_unchanged_positive=float(z['positive/alternative_unchanged'][-1,g:2*g].mean()),
                         alternative_semantic_baseline=float(z['no_steering/alternative_semantic'][-1,g:2*g].mean()),
                         alternative_semantic_positive=float(z['positive/alternative_semantic'][-1,g:2*g].mean()),
                         patch_donor_valid=donor_valid,patch_donor_total=g)
            summaries.append(summary)
    write('STEERING_INPUT_BASELINE.csv',nuisance);write('STEERING_SIGN_SPECIFICITY.csv',rows)
    write('STEERING_DIRECTION_DIAGNOSTICS.csv',direction_checks)
    write('STEERING_NATURAL_RECOMPUTATION.csv',natural);write('STEERING_ACTIVATION_AUDIT.csv',activations)
    write('STEERING_CONCLUSION_METRICS.csv',summaries);write('STEERING_CONTROLS.csv',controls+extra_controls)
    dump=dict(graph_splits_disjoint=True,unique_graphs=224,models=audit_checks)
    OUTPUTS[ROOT/'STEERING_FINAL_VALIDATION.json']=json.dumps(dump,indent=2).encode('utf-8')
    text += ['',
       '**关键混杂：Loop5 的输入两位基线 `parent != self 且 reach=1` 在这些配对样本上就是100%准确。** 因为非法/Pending都被构造为self-parent，合法两组都不是self。它不需要任何内部错误检测。因此即使神经方向的held-out BA为100%，也只能说明编码了该构造差异，不能证明一般语义正确性方向。',
       '替代合法parent对照排除了“只能识别canonical标签”的一种解释，但没有排除self指针、reach位、父节点位置/度数等直接输入差异。所有评价目标均来自固定n=128并在图内匹配；深度分布见manifest，不能外推到其他规模/深度。','',
       '### 2. 有符号干预与非特异扰动：配对差','',
       '指标是Loop5..12目标有效率的平均值差，相当于恢复速度/持续保持的曲线指标；不是终点恢复率差。', '',
       '|模型|状态|正向减去的对照|曲线差|配对图95%区间|','|---|---|---|---:|---|']
    for r in rows:
        text.append(f"|{r['model']}|{r['subset']}|{r['contrast']}|{pp(r['difference'])}|[{100*r['ci_low']:.2f}, {100*r['ci_high']:.2f}] pp|")
    text += ['', '### 3. 终点恢复、干净保持、整图FS和合法替代parent','',
       '|模型|Dirty终点：无→正|Clean终点：无→正|受损图FS：无→正|替代parent原指针保留：无→正|仍为语义合法替代parent：无→正|',
       '|---|---|---|---|---|---|']
    for s in summaries:
        text.append('|'+ '|'.join([s['model']]+[p(s[a])+' → '+p(s[b]) for a,b in [('dirty_endpoint_baseline','dirty_endpoint_positive'),('clean_endpoint_baseline','clean_endpoint_positive'),('graph_fs_dirty_baseline','graph_fs_dirty_positive'),('alternative_unchanged_baseline','alternative_unchanged_positive'),('alternative_semantic_baseline','alternative_semantic_positive')]])+'|')
    text += ['',
       '若终点相同但曲线有差，只能说加速/延迟了恢复。若目标恢复提高而整图FS不提高，不能说完整BFS算法更成功。替代parent变成canonical仍可能语义合法，但不算保留原替代指针；上表将这两者分开。','',
       '### 4. 路径相似性尚不足以确认共享机制','',
       '选定位置可比较，但多个位置probe同分时按预定顺序优先Parent Read/更早循环。共同选中一个位置可能来自这个tie-break，不是唯一关键层的证明。这里只干预了开发集筛出的配置，没有穷尽各层的因果作用，也没有跨模型坐标对齐或跨seed复制。',
       '', '### 5. 普通重算和分布偏移仍是有力解释','',
       '|模型|自然目标合法率Loop4→12|自然整图FS Loop4→12|','|---|---|---|']
    for r in natural:text.append(f"|{r['model']}|{p(r['target_valid_loop4'])} → {p(r['target_valid_loop12'])}|{p(r['graph_fs_loop4'])} → {p(r['graph_fs_loop12'])}|")
    text += ['',
       '目标被强制设置成one-hot，hidden仍来自自然轨迹，对连续模型可以造成状态/hidden不一致。正向或patching收益可能是在改变重新计算的输入，而不是识别并修复错误。Shuffled-label也可能有效，必须看上述正向−shuffled的直接配对差，不能只比较各自对baseline的区间。',
       'Shuffled-label方向与选定方向的余弦分别为：'+ '；'.join(f"{r['model']} {r['cosine_with_selected']:.4f}" for r in direction_checks if r['control']=='shuffled_labels')+'。有限样本的打乱均值差在归一化后可能仍沿主要输入差异，不能假定它必然正交；三条独立随机方向也另存了余弦。',
       '替代parent采用第一个合法备选，存在低编号偏置；这是pilot的一个明确限制。下一轮应随机化并匹配父节点编号/度数，而不是直接把当前probe视为一般错误表示。',
       'Patching donor是同图canonical-initialized分支，不保证后来每个时刻都正确。实际干预时donor正确数分别为：'+ '；'.join(f"{s['model']} {s['patch_donor_valid']}/{s['patch_donor_total']}" for s in summaries)+'。这项控制依然是oracle-assisted，不是可部署的错误检测。',
       '', '### 是否扩展到24个模型','',
       '**本次不自动扩展。** 四模型Pilot的权重不变、图划分、激活时序与对照已完整验证，但self-parent构造使输入位分类器已满分。应先增加非self的非法parent（错误距离、错误边）并匹配父节点位置/度数，检验方向是否超越“离开self指针”的输入修正；再用更多seed和规模复制有符号效应。当前证据不支持“已经发现主动错误检测机制”。','']
    report=ROOT/'STEERING_PILOT_REPORT.md';old=content(report);marker='## 实际结果与研究判断'
    if marker in old:old=old[:old.index(marker)]
    OUTPUTS[report]=(old+'\n'+'\n'.join(text)).encode('utf-8')
    final_content={p:data for p,data in CACHE.items() if p.parent==ROOT}
    final_content.update(OUTPUTS)
    integrity={p.name:hashlib.sha256(data).hexdigest() for p,data in final_content.items()}
    OUTPUTS[ROOT/'DELIVERABLE_SHA256.json']=json.dumps(integrity,indent=2).encode('utf-8')
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda pair:pair[0].write_bytes(pair[1]),OUTPUTS.items()))
    print('FINAL_VALIDATION_PASSED',json.dumps(summaries),flush=True)


if __name__=='__main__':main()
