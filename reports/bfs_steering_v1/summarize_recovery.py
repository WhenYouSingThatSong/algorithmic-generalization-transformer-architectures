"""Read-only audit of frozen recovery inputs, followed by independent outputs."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO = Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/algorithmic-generalization-transformer-architectures')
EXP = REPO / 'bfs_2x2_v1'
FORMAL = EXP / 'reports/formal_test_v1'
RAW = FORMAL / 'raw'
OUT = REPO / 'reports/bfs_steering_v1'
CAPS = ('2L256', '4L384')
SEEDS = (42, 1234, 2025)
CONDITIONS = set(itertools.product(('natural', 'teacher'), ('parent', 'reach', 'both'), ('swap', 'onehot'), (False, True)))


def ratio(a, b):
    return a / b if b else None


def write_csv(name, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: 'NA' if v is None else v for k, v in row.items()})


def read_one(cap, group, seed, n):
    run = f'{cap}_{group}_seed{seed}'
    path = RAW / run / f'recovery_n{n}.json'
    raw = path.read_bytes()
    obj = json.loads(raw)
    errors = []
    ident = dict(run=run, capacity=cap, group=group, seed=seed, n=n)
    blocks = obj['results']
    keys = [(b['start'], b['condition'], b['operation'], b['static_off']) for b in blocks]
    if len(keys) != 24 or set(keys) != CONDITIONS:
        errors.append('condition coverage/duplicates')
    if obj['n'] != n or obj['post_loops'] != 8:
        errors.append('n/post_loops mismatch')
    rows, timing = [], []
    for block in blocks:
        base = dict(ident, injection_loop=obj['injection_loop'], **{k: block[k] for k in ('start', 'condition', 'operation', 'static_off')})
        curve = block['curve']
        if [v['post_loop'] for v in curve] != list(range(9)):
            errors.append(f'{keys}: incomplete curve')
        for field in ('graphs', 'eligible', 'other_base', 'children_base'):
            if len({v[field] for v in curve}) != 1:
                errors.append(str(base) + ': denominator changes across curve: ' + field)
        if curve[0]['target_recovered'] != 0:
            errors.append(str(base) + ': target recovered at injection loop0')
        for point in curve:
            label = str((block['start'], block['condition'], block['operation'], block['static_off'], point['post_loop']))
            g, e = point['graphs'], point['eligible']
            if g != 1024 or not 0 <= e <= g:
                errors.append(label + ': bad graph/eligible denominator')
            for num, den in [('target_recovered', 'eligible'), ('other_retained', 'other_base'), ('children_broken', 'children_base'), ('semantic_fs', 'graphs'), ('exact_fs', 'graphs')]:
                if not 0 <= point[num] <= point[den]:
                    errors.append(label + ': ' + num + ' out of range')
            expected = dict(recovery_rate=ratio(point['target_recovered'], e),
                            retention=ratio(point['other_retained'], point['other_base']),
                            regression=ratio(point['other_base']-point['other_retained'], point['other_base']),
                            child_propagation=ratio(point['children_broken'], point['children_base']),
                            semantic_fs_rate=ratio(point['semantic_fs'], g), exact_fs_rate=ratio(point['exact_fs'], g))
            for k, value in expected.items():
                if value is None and point.get(k) is not None:
                    errors.append(label + ': zero denominator not NA for ' + k)
                elif value is not None and (point.get(k) is None or not math.isclose(value, point[k], abs_tol=1e-10)):
                    errors.append(label + ': rate mismatch for ' + k)
            rows.append(dict(base, absolute_loop=obj['injection_loop']+point['post_loop'], **point,
                             invalid_to_valid_target=point['target_recovered'],
                             invalid_to_invalid_target=e-point['target_recovered'],
                             valid_to_invalid_other=point['other_base']-point['other_retained'],
                             valid_to_valid_other=point['other_retained']))
        h = curve[0]
        # These are sparse integer Counter entries, not missing measured rates.
        first = {f'first_{k}': h.get(f'first_{k}', 0) for k in range(1, 9)}
        censored = h.get('censored', 0)
        if sum(first.values()) + censored != h['eligible']:
            errors.append(str(base) + ': first-hit/censor count mismatch')
        if h.get('sustained', 0) + h.get('relapsed', 0) + censored != h['eligible']:
            errors.append(str(base) + ': sustained/relapsed/censor count mismatch')
        timing.append(dict(base, eligible=h['eligible'], censored=censored, sustained=h.get('sustained', 0), relapsed=h.get('relapsed', 0), **first))
    record = dict(ident, path=str(path), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw),
                  blocks=len(blocks), rows=len(rows), plan_sha256=obj['plan_sha256'],
                  injection_loop=obj['injection_loop'], eligible_min=min(p['eligible'] for p in rows),
                  eligible_max=max(p['eligible'] for p in rows), zero_eligible_rows=sum(p['eligible']==0 for p in rows), errors=errors)
    return record, rows, timing


def fmt(v):
    return 'NA' if v is None else f'{100*v:.2f}%'


def stats(values):
    xs = [v for v in values if v is not None]
    return (statistics.mean(xs) if xs else None, statistics.stdev(xs) if len(xs)>1 else None, len(xs))


def main():
    jobs = list(itertools.product(CAPS, 'ABCD', SEEDS, (32, 64, 128)))
    audits, rows, timings = [], [], []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = {pool.submit(read_one, *j): j for j in jobs}
        for f in as_completed(futures):
            audit, records, times = f.result()
            audits.append(audit); rows.extend(records); timings.extend(times)
            print(json.dumps(dict(event='audited', file=audit['path'], errors=len(audit['errors']), completed=len(audits))), flush=True)
    def read_done(job):
        cap, group, seed = job
        run = f'{cap}_{group}_seed{seed}'
        d = dict(run=run)
        for label, path in [('training', EXP/'runs'/run/'DONE'), ('formal_evaluation', RAW/run/'DONE')]:
            try:
                d[label+'_done_text'] = path.read_text().strip()
                d[label+'_done_exists'] = True
            except FileNotFoundError:
                d[label+'_done_text'] = None
                d[label+'_done_exists'] = False
        d['done_mentions_recovery'] = 'recovery' in (d['formal_evaluation_done_text'] or '')
        return d
    with ThreadPoolExecutor(max_workers=12) as pool:
        done = list(pool.map(read_done,itertools.product(CAPS,'ABCD',SEEDS)))
    print('DONE_STATUS_READ',flush=True)
    plan_counts = {n: len({a['plan_sha256'] for a in audits if a['n']==n}) for n in (32,64,128)}
    all_errors = [(a['path'], e) for a in audits for e in a['errors']]
    expected_paths = {str(RAW / f'{c}_{g}_seed{s}' / f'recovery_n{n}.json') for c,g,s,n in jobs}
    unexpected = sorted(str(p) for p in RAW.glob('*/recovery_n*.json') if str(p) not in expected_paths)
    if any(v != 1 for v in plan_counts.values()):
        all_errors.append(('plans', 'plan hashes differ between models'))
    summary = dict(expected_files=72, parsed_files=len(audits), models=24, condition_blocks=len(timings),
                   curve_rows=len(rows), zero_eligible_blocks=sum(t['eligible']==0 for t in timings),
                   shared_plan_hash_count_by_n=plan_counts, errors=all_errors,
                   unexpected_recovery_files=unexpected,
                   note='DONE marks are separately inventoried; formal evaluation DONE is not proof of recovery completion. JSON coverage and counter consistency are verified directly.')
    # All original reads/validation precede independent result writes.
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'RECOVERY_AUDIT.json').write_text(json.dumps(dict(summary=summary, files=sorted(audits,key=lambda a:a['path']), done=done), indent=2))
    write_csv('RECOVERY_DONE_STATUS.csv', done)
    rows.sort(key=lambda r:(r['run'],r['n'],r['start'],r['condition'],r['operation'],r['static_off'],r['post_loop']))
    write_csv('RECOVERY_ALL_CONDITIONS.csv', rows)
    write_csv('RECOVERY_FIRST_HIT_TIMES.csv', timings)
    if all_errors:
        raise RuntimeError(f'Audit found {len(all_errors)} integrity errors; raw outputs saved, interpretive aggregation stopped')
    endpoints = [r for r in rows if r['post_loop']==8]
    write_csv('RECOVERY_ENDPOINTS.csv', endpoints)
    primary = [r for r in endpoints if r['start']=='natural' and r['operation']=='swap' and not r['static_off']]
    aggregated = []
    for cap,n,cond,g in itertools.product(CAPS,(32,64,128),('parent','reach','both'),'ABCD'):
        subset=[r for r in primary if (r['capacity'],r['n'],r['condition'],r['group'])==(cap,n,cond,g)]
        a=dict(capacity=cap,n=n,condition=cond,group=g,seeds=len(subset),eligible=sum(r['eligible'] for r in subset),eligible_per_seed=';'.join(str(r['eligible']) for r in sorted(subset,key=lambda r:r['seed'])))
        for metric in ['recovery_rate','retention','regression','semantic_fs_rate','child_propagation']:
            mean,sd,k=stats([r[metric] for r in subset]);a.update({metric+'_mean':mean,metric+'_std':sd,metric+'_defined_seeds':k})
        a['recovery_pooled']=ratio(sum(r['target_recovered'] for r in subset),a['eligible'])
        aggregated.append(a)
    write_csv('RECOVERY_GROUP_SUMMARY.csv',aggregated)
    paired=[]
    for cap,n,cond in itertools.product(CAPS,(32,64,128),('parent','reach','both')):
        for left,right in [('B','A'),('D','C'),('C','A'),('D','B')]:
            for seed in SEEDS:
                a=next(r for r in primary if (r['capacity'],r['n'],r['condition'],r['group'],r['seed'])==(cap,n,cond,left,seed))
                b=next(r for r in primary if (r['capacity'],r['n'],r['condition'],r['group'],r['seed'])==(cap,n,cond,right,seed))
                paired.append(dict(capacity=cap,n=n,condition=cond,seed=seed,contrast=left+'-'+right,
                                   eligible_left=a['eligible'],eligible_right=b['eligible'],
                                   recovery_difference=a['recovery_rate']-b['recovery_rate'] if a['recovery_rate'] is not None and b['recovery_rate'] is not None else None,
                                   retention_difference=a['retention']-b['retention'] if a['retention'] is not None and b['retention'] is not None else None))
    write_csv('RECOVERY_PAIRED_DIFFERENCES.csv',paired)
    formal=list(csv.DictReader((FORMAL/'PER_SEED_SUMMARY.csv').open()))
    links=[]
    for r in primary:
        s={int(v['loop']):v for v in formal if v['run']==r['run'] and int(v['n'])==r['n']}
        links.append(dict(run=r['run'],capacity=r['capacity'],group=r['group'],seed=r['seed'],n=r['n'],condition=r['condition'],eligible=r['eligible'],dirty_target_recovery=r['recovery_rate'],dirty_graph_semantic_fs=r['semantic_fs_rate'],clean_graph_semantic_fs_loop4=float(s[4]['semantic_fs']),clean_graph_semantic_fs_loop12=float(s[12]['semantic_fs'])))
    write_csv('RECOVERY_VS_FORMAL_FS.csv',links)
    transitions=list(csv.DictReader((FORMAL/'LOOP_TRANSITIONS.csv').open()))
    for t in transitions:
        total=int(t['graphs']); valid=round(float(t['semantic_fs_loop4'])*total)
        t.update(valid_graphs_loop4=valid,invalid_graphs_loop4=total-valid,
                 clean_graph_retention=ratio(valid-int(t['semantic_worse']),valid),
                 clean_graph_regression=ratio(int(t['semantic_worse']),valid),
                 clean_graph_recovery=ratio(int(t['semantic_improved']),total-valid))
    write_csv('CLEAN_LOOP4_TO12_TRANSITIONS.csv',transitions)
    lines=['# Recovery 最终独立汇总','',f'核验：{len(audits)}/72 个 JSON、24 个模型、{len(timings)} 个条件、{len(rows)} 个曲线点；完整性错误 0。',
           f"零 eligible 条件数：{summary['zero_eligible_blocks']}，这些恢复率保持 NA。每个文件包含 1024 张图和 24 个条件。",'',
           'A/B 为离散反馈，C/D 为连续反馈；B/D 有纠错训练。均值按 seed 等权，标准差是样本标准差；pooled 比率另列，不能把重复条件当独立样本。',
           '主条件：natural 起点、swap、static 输入开启、注入后第 8 次更新。Teacher 起点、onehot、static_off 均单独保存在全条件表中，不混入主比较。','',
           '## 主结果：恢复率与分母','',
           '|容量|n|污染|组|恢复率 mean ± SD|三 seed 合计 eligible|各 seed eligible|未污染节点保持率|受损轨迹整图 Semantic FS|',
           '|---|---:|---|---|---|---:|---|---|---|']
    for a in aggregated:
        lines.append(f"|{a['capacity']}|{a['n']}|{a['condition']}|{a['group']}|{fmt(a['recovery_rate_mean'])} ± {fmt(a['recovery_rate_std'])}|{a['eligible']}|{a['eligible_per_seed']}|{fmt(a['retention_mean'])}|{fmt(a['semantic_fs_rate_mean'])}|")
    lines += ['', '## 同容量的配对差异', '', '|容量|n|污染|对比|恢复率差 mean ± SD（百分点）|可比较 seed 数|', '|---|---:|---|---|---|---:|']
    for cap,n,cond,contrast in itertools.product(CAPS,(32,64,128),('parent','reach','both'),('B-A','D-C','C-A','D-B')):
        vals=[r['recovery_difference'] for r in paired if (r['capacity'],r['n'],r['condition'],r['contrast'])==(cap,n,cond,contrast)]
        mean,sd,k=stats(vals)
        lines.append(f'|{cap}|{n}|{cond}|{contrast}|{fmt(mean)} ± {fmt(sd)}|{k}|')
    lines += ['', '## 口径与可识别性', '',
      '- eligible 是注入前目标语义正确、注入后变错的图数。不同模型的 eligible 不同，即使图和目标配对，条件恢复率也不是相同子人群的因果比较。',
      '- raw 的 other_base/other_retained 是受损轨迹中“原本正确且未被注入的其他节点”的分母/保留数；不能把它称作独立干净轨迹的 Clean Retention。',
      '- Invalid→Valid(target) = target_recovered / eligible；Valid→Invalid(other) = (other_base − other_retained) / other_base。均相对注入时基线，不是逐相邻轮转移。原始聚合计数不足以还原每一轮的逐样本状态转移。',
      '- 干净轨迹 Loop4→12 的逐图改善/退化来自独立的正式 LOOP_TRANSITIONS.csv；完整拷贝保存在 CLEAN_LOOP4_TO12_TRANSITIONS.csv，正式 Semantic FS 联表在 RECOVERY_VS_FORMAL_FS.csv。',
      '- 原恢复注入时刻由各规模的冻结 plan 决定，逐文件 injection_loop 已保留；不能统一把 post_loop 8 称为绝对 Loop12。Steering 将单独固定 Loop4 注入。',
      '- 首次恢复时间 1..8 单列；从未恢复者右删失。sustained/relapsed 是恢复后是否再失效，不等于终点是否恢复；两者分开保留。',
      '- Recovery 高而整图 FS 低可以同时存在：前者只问已被选为合格的一个目标，后者要求所有节点同时正确。不能以局部恢复代替算法整体成功。',
      '- Continuous vs Discrete 同时改变 soft/hard 反馈、跨轮 hidden 和梯度路径，是表示包比较；不能单独归因于 hidden。',
      '- 3 个 seed 只支持描述性比较。没有根据最佳 seed 删样本，没有把 NA 当 0，没有把所有条件重复计作独立重复。',
      '', '## DONE 状态', '',
      f"训练 DONE：{sum(d['training_done_exists'] for d in done)}/24；正式评估目录 DONE：{sum(d['formal_evaluation_done_exists'] for d in done)}/24；其中明确写到 recovery 的 DONE：{sum(d['done_mentions_recovery'] for d in done)}/24。",
      'DONE 文本与 JSON SHA256 全部记录在 RECOVERY_AUDIT.json 和 RECOVERY_DONE_STATUS.csv。是否完整以 72 文件的模型/条件/曲线/分母核验为准，不以旧报告中的“运行中”字样为准。',
      '', '## 输出', '',
      'RECOVERY_ALL_CONDITIONS.csv：全条件全部循环、原始计数与 NA；RECOVERY_ENDPOINTS.csv：终点；RECOVERY_FIRST_HIT_TIMES.csv：首次恢复与删失；RECOVERY_GROUP_SUMMARY.csv：分 seed 均值/标准差和 pooled 恢复率；RECOVERY_PAIRED_DIFFERENCES.csv：配对差异。']
    (OUT/'RECOVERY_FINAL_SUMMARY.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
