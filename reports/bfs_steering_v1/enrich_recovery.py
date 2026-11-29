"""Add numerical interpretation using only the independently exported tables."""
import csv
import math
from pathlib import Path
import statistics as st

ROOT=Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/algorithmic-generalization-transformer-architectures/reports/bfs_steering_v1')


def load(name):return list(csv.DictReader((ROOT/name).open()))
def number(x):return None if x in ('','NA',None) else float(x)
def mean(xs):
    xs=[x for x in xs if x is not None]
    return st.mean(xs) if xs else None
def pct(x):return 'NA' if x is None else f'{100*x:.2f}%'
def pp(x):return 'NA' if x is None else f'{100*x:+.2f} pp'


def main():
    groups=load('RECOVERY_GROUP_SUMMARY.csv');paired=load('RECOVERY_PAIRED_DIFFERENCES.csv')
    links=load('RECOVERY_VS_FORMAL_FS.csv');clean=load('CLEAN_LOOP4_TO12_TRANSITIONS.csv')
    intro=['## 数值结论与解释','']
    for cap in ('2L256','4L384'):
        a={r['group']:r for r in groups if r['capacity']==cap and r['n']=='128' and r['condition']=='parent'}
        intro.append(f"- {cap}、n=128、自然起点 parent 污染：A/B/C/D 的条件目标恢复率分别是 "+'、'.join(pct(number(a[g]['recovery_rate_mean']))+f"（{a[g]['recovery_rate_defined_seeds']}/3个有效seed）" for g in 'ABCD')+'。')
        for contrast in ('B-A','D-C','C-A','D-B'):
            rs=[r for r in paired if r['capacity']==cap and r['n']=='128' and r['condition']=='parent' and r['contrast']==contrast]
            values=[number(r['recovery_difference']) for r in rs];defined=[x for x in values if x is not None]
            intro.append(f"  - {contrast}：seed 配对差均值 {pp(mean(values))}，样本SD {pct(st.stdev(defined)) if len(defined)>1 else 'NA'}，可比较 {len(defined)}/3 个 seed；原始差值 "+'、'.join(pp(x) for x in values)+'。')
    intro += ['', '这些数是“注入前本来正确、注入后变错”的目标条件恢复率。4L384 A 的三个 seed 的 eligible 为1024、10、0，最后一个恢复率为NA；C也有一个seed的eligible为0。失败模型可能只剩少量容易节点进入分母，因此不能把较高条件恢复率直接解释为模型更强。每个 seed 的 eligible 和正式 FS 见下表。','',
              '|模型|n=128 parent eligible|目标恢复率|受损轨迹图FS|正式干净FS Loop4|正式干净FS Loop12|',
              '|---|---:|---:|---:|---:|---:|']
    for r in links:
        if r['n']=='128' and r['condition']=='parent':
            intro.append('|'+ '|'.join([r['run'],r['eligible']]+[pct(number(r[k])) for k in ['dirty_target_recovery','dirty_graph_semantic_fs','clean_graph_semantic_fs_loop4','clean_graph_semantic_fs_loop12']])+'|')
    intro+=['','### Continuous vs Discrete：在 seed 内平衡纠错因素','',
            '下列表示包差异先在同 seed 计算 0.5×[(C−A)+(D−B)]，再跨 seed 描述性汇总。若任一配对率没有定义，该 seed 的整体效应也为 NA；没有把不同 eligible 子人群伪装成相同样本。', '',
            '|容量|n|污染|连续−离散均值|SD|有效seed数|','|---|---:|---|---:|---:|---:|']
    effects=[]
    for cap in ('2L256','4L384'):
        for n in ('32','64','128'):
            for cond in ('parent','reach','both'):
                values=[]
                for seed in ('42','1234','2025'):
                    rs={r['contrast']:number(r['recovery_difference']) for r in paired if (r['capacity'],r['n'],r['condition'],r['seed'])==(cap,n,cond,seed)}
                    value=.5*(rs['C-A']+rs['D-B']) if rs['C-A'] is not None and rs['D-B'] is not None else None
                    effects.append(dict(capacity=cap,n=n,condition=cond,seed=seed,continuous_minus_discrete=value))
                    if value is not None:values.append(value)
                intro.append(f"|{cap}|{n}|{cond}|{pp(mean(values))}|{pct(st.stdev(values)) if len(values)>1 else 'NA'}|{len(values)}|")
    with (ROOT/'RECOVERY_FEEDBACK_EFFECTS.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(effects[0]));w.writeheader()
        w.writerows({k:('NA' if v is None else v) for k,v in r.items()} for r in effects)
    intro+=['','### 干净轨迹 Loop4→12：逐图改善与退化','',
            '每个模型的分母是 Loop4 已正确的图（保持/退化）或尚未正确的图（恢复），不是固定把1024作条件率分母。下表图数按三个 seed 取均值，保持率只在分母非零的 seed 上汇总，完整分母保留于 CSV。','',
            '|容量|n|组|改善图数均值|退化图数均值|干净图保持率均值|可定义seed数|','|---|---:|---|---:|---:|---:|---:|']
    for cap in ('2L256','4L384'):
        for n in ('32','64','128'):
            for g in 'ABCD':
                rs=[r for r in clean if (r['capacity'],r['n'],r['group'])==(cap,n,g)]
                retention=[number(r['clean_graph_retention']) for r in rs]
                intro.append(f"|{cap}|{n}|{g}|{mean([float(r['semantic_improved']) for r in rs]):.2f}|{mean([float(r['semantic_worse']) for r in rs]):.2f}|{pct(mean(retention))}|{sum(v is not None for v in retention)}|")
    intro+=['',
       '不能把离散组一概称为完全吸收。例如 2L256 A seed42 的 n=128 从 Loop4 到12有121张图语义改善；4L384 B seed1234 有53张改善。另一方面，连续 D 在 n=32 上大量退化，与 n=128 上改善并存。',
       '', '### Recovery 与正式 Semantic FS 的关系','',
       '局部目标恢复与整体算法成功是不同问题。恢复分母先筛选了原本正确目标，其他节点可能早已错误；整图 Semantic FS 要所有节点同时正确。表中的分离现象不能只用“合法替代parent”解释，还可能是其他节点/祖先链未修复。',
       'Teacher起点会把离散算法状态换成标签one-hot，同时保留自然hidden；对连续模型这属于分布改变。static_off 是删除原图输入的干预，也改变了任务信息。两者均不可与 natural/static_on 主条件合并后宣称普遍恢复机制。',
       '原 Recovery 中 children_base 可能很小甚至为0；全部条件保留了该分母，NA保持NA。对子节点传播不能仅凭一个比率作结论。',
       '', '### 研究结论的边界','',
       '现有72文件足以描述恢复、保持、退化、容量和seed差异；不足以证明模型主动检测错误。尤其缺少同条件干净目标轨迹和逐样本恢复路径，无法从聚合计数判断某次更新究竟是识别错误后的修复，还是输入图驱动的普通重算。后续 Pilot 用匹配激活、符号/随机/打乱对照和干净目标保持来缩小这些解释空间。','']
    p=ROOT/'RECOVERY_FINAL_SUMMARY.md';old=p.read_text()
    marker='## 数值结论与解释'
    if marker in old:old=old[:old.index(marker)]
    p.write_text(old+'\n'+'\n'.join(intro))
    print('RECOVERY_INTERPRETATION_COMPLETE',flush=True)


if __name__=='__main__':main()
