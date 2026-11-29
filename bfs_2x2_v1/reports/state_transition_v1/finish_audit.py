"""Additional interpretation, readable core-case figures, and delivery verification."""
import csv,json,hashlib,zipfile,itertools
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageOps,ImageDraw

ROOT=Path(__file__).resolve().parent
def read(name):
    with (ROOT/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (ROOT/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:('NA' if v is None else v) for k,v in r.items()} for r in rows)
def main():
    from analyze_transitions import from_counts
    curves=read('LOOP_TRANSITION_CURVES.csv');errors=read('ERROR_TYPE_BREAKDOWN.csv');strata=read('REGRESSION_STRATA.csv')
    nodes=read('NODE_TRANSITIONS.csv');graphs=read('GRAPH_TRANSITIONS.csv');histories=read('GRAPH_HISTORY_SUMMARY.csv')
    peaks=[]
    for run,n,unit in sorted(set((r['run'],r['n'],r['unit']) for r in curves)):
        for window in [1,5]:
            rs=[r for r in curves if (r['run'],r['n'],r['unit'])==(run,n,unit) and int(r['loop_to'])>=window]
            for event in ['IV','VI']:
                m=max(int(r[event]) for r in rs)
                peaks.append(dict(run=run,n=n,unit=unit,window=f'{window-1}-12',event=event,max_count=m,
                    destination_loops=';'.join(r['loop_to'] for r in rs if int(r[event])==m),total_event_count=sum(int(r[event]) for r in rs)))
    write('LOOP_EVENT_PEAKS.csv',peaks)
    seeds=[42,1234,2025]
    plt.rcParams.update({'font.size':10,'savefig.dpi':170})
    fig,ax=plt.subplots(2,2,figsize=(12,7.5),layout='constrained')
    for j,n in enumerate([32,128]):
        for si,s in enumerate(seeds):
            for i,unit in enumerate(['graph_semantic_fs','node_semantic_joint']):
                rs=sorted([r for r in curves if r['run']==f'4L384_D_seed{s}' and int(r['n'])==n and r['unit']==unit],key=lambda r:int(r['loop_to']))
                values=[float(rs[0]['initial_valid_rate'])]+[float(r['final_valid_rate']) for r in rs]
                ax[i,j].plot(range(13),values,marker='o',markersize=3,label=f'seed {s}',color=f'C{si}')
                ax[i,j].set(title=f'4L384 D n={n}: {unit}',xlabel='Loop',ylabel='Valid fraction',ylim=(-.02,1.04));ax[i,j].axvline(4,color='grey',lw=.8);ax[i,j].grid(alpha=.2)
        ax[0,j].legend()
    fig.suptitle('Core case: full observed trajectory, not only endpoint averages')
    fig.savefig(ROOT/'figures/07_D_full_loop_validity.png');plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    kinds=['missing_edge','wrong_distance','source_convention','unreachable_convention','out_of_bounds']
    for j,n in enumerate([32,128]):
        bottom=np.zeros(3)
        for ki,kind in enumerate(kinds):
            vals=[sum(int(r['count']) for r in errors if r['run']==f'4L384_D_seed{s}' and int(r['n'])==n and r['subset']=='node_VI' and r['loop']=='12' and r['error_family']=='exclusive_parent_cause' and r['error_type']==kind) for s in seeds]
            if any(vals):ax[j].bar(range(3),vals,bottom=bottom,label=kind,color=f'C{ki}')
            bottom+=vals
        for k,v in enumerate(bottom):ax[j].text(k,v+.015*max(bottom),str(int(v)),ha='center',va='bottom')
        ax[j].set(title=f'n={n}: endpoint-regressed nodes',xticks=range(3),xticklabels=[str(s) for s in seeds],ylabel='Node count',ylim=(0,max(bottom)*1.16));ax[j].legend()
    fig.suptitle('4L384 D: all endpoint VI nodes have parent errors; no reach errors')
    fig.savefig(ROOT/'figures/08_D_error_types.png');plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for j,kind in enumerate(['out_degree','bfs_distance']):
        bins=sorted(set(r['bin'] for r in strata if r['run']=='4L384_D_seed42' and r['n']=='32' and r['stratum']==kind),key=lambda x:int(x.split('-')[0] or '-1'))
        for si,s in enumerate(seeds):
            rs={r['bin']:r for r in strata if r['run']==f'4L384_D_seed{s}' and r['n']=='32' and r['stratum']==kind}
            vals=[float(rs[b]['regression_rate']) if rs[b]['regression_rate']!='NA' else np.nan for b in bins]
            ax[j].plot(range(len(bins)),vals,marker='o',label=f'seed {s}')
        ax[j].set(title=f'n32: {kind}',xticks=range(len(bins)),xticklabels=bins,ylabel='VI / initially valid nodes',ylim=(-.02,1.02));ax[j].tick_params(axis='x',rotation=20);ax[j].grid(alpha=.2);ax[j].legend()
    fig.suptitle('4L384 D regression risk by stratum; missing points mean NA, not zero')
    fig.savefig(ROOT/'figures/09_D_regression_strata.png');plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for i,unit in enumerate(['node_semantic_joint','graph_semantic_fs']):
        for j,n in enumerate([32,128]):
            for si,s in enumerate(seeds):
                rs=sorted([r for r in curves if r['run']==f'4L384_D_seed{s}' and int(r['n'])==n and r['unit']==unit and int(r['loop_to'])>=5],key=lambda r:int(r['loop_to']))
                for k,style in [('IV','-'),('VI','--')]:ax[i,j].plot(range(5,13),[int(r[k]) for r in rs],style,marker='o',markersize=3,color=f'C{si}',label=f'{s} {k}')
            ax[i,j].set(title=f'n={n}: {unit}',xlabel='Destination loop',ylabel='Adjacent transition count');ax[i,j].grid(alpha=.2)
    ax[0,0].legend(ncol=2,fontsize=8);fig.suptitle('4L384 D extra-loop transitions: zoom into Loop4 to Loop12')
    fig.savefig(ROOT/'figures/10_D_extra_loop_zoom.png');plt.close(fig)
    # Audit coverage and identity against the original snapshot independently of table rendering.
    z=zipfile.ZipFile(ROOT/'source_snapshot.zip');f='bfs_2x2_v1/reports/formal_test_v1';manifest=json.loads(z.read(f+'/manifest.json'))
    plan=json.loads(z.read('bfs_2x2_v1/data/recovery_plan_manifest.json'))
    source_manifest=json.loads(z.read('SOURCE_MANIFEST.json'))
    field_rows=[]
    for cap,g,s,n in itertools.product(['2L256','4L384'],'ABCD',seeds,[32,64,128]):
        run=f'{cap}_{g}_seed{s}';r=json.loads(z.read(f'{f}/raw/{run}/recovery_n{n}.json'))
        assert {(b['start'],b['condition'],b['operation'],b['static_off']) for b in r['results']}==set(itertools.product(['natural','teacher'],['parent','reach','both'],['swap','onehot'],[False,True]))
        assert r['plan_sha256']==plan[str(n)]['sha256']
        cfg=json.loads(z.read(f'bfs_2x2_v1/runs/{run}/config.json'))
        assert cfg['data']['test'][str(n)]['sha256']==next(d['sha256'] for d in manifest['test_data'] if d['split']==f'test_n{n}')
        import io
        file=f'{f}/raw/{run}/n{n}_graphs.npz'
        with np.load(io.BytesIO(z.read(file)),allow_pickle=False) as a:
            for key in a.files:field_rows.append(dict(run=run,n=n,file=file,field=key,shape=str(a[key].shape),dtype=str(a[key].dtype)))
    write('RAW_FILE_FIELDS.csv',field_rows)
    assert all(r['config_hash_matches']=='True' for r in read('MODEL_MANIFEST_AUDIT.csv'))
    assert all(r['formal_vs_pilot_natural_loop4_target_equal']=='True' for r in read('PILOT_FORMAL_CROSSCHECK.csv'))
    original_summary=list(csv.DictReader(__import__('io').StringIO(z.read(f+'/LOOP_TRANSITIONS.csv').decode('utf-8-sig'))))
    for r in graphs:
        old=next(x for x in original_summary if x['run']==r['run'] and x['n']==r['n'])
        assert int(old['semantic_improved'])==int(r['IV']) and int(old['semantic_worse'])==int(r['VI'])
        assert int(old['semantic_same'])==int(r['VV'])+int(r['II'])
    injected=[]
    for r in read('RECOVERY_DENOMINATOR_AUDIT.csv'):
        ident={k:r[k] for k in ['run','capacity','group','seed','n','start','corruption','operation','static_off','source_file','source_sha256']}
        injected.append(dict(ident,dataset='injected_recovery_eligible_targets',unit='target_semantic_joint',loop_from=r['injection_loop'],loop_to=r['endpoint_loop'],
            **from_counts(int(r['recovered12_or_post8']),0,0,int(r['persistent_error']))))
    write('ORIGINAL_RECOVERY_TARGET_TRANSITIONS.csv',injected)
    unified=[r for r in read('STATE_TRANSITION_COUNTS.csv') if r['dataset']!='injected_recovery_eligible_targets']
    # Preserve NA rather than Python None when using this simple table writer.
    injected_serial=[{k:('NA' if v is None else v) for k,v in r.items()} for r in injected]
    write('STATE_TRANSITION_COUNTS.csv',unified+injected_serial)
    # Compact narrative that answers seed consistency and hidden regressions explicitly.
    intro=['## 关键解读补充','',
        '**n128的改善并非三个Seed一致。** seed42修复700张图、退化1张；seed1234修复3张、退化5张；seed2025没有初始错误图可恢复、退化3张。均值从76.95%到99.54%的上升几乎全部来自seed42，不能写成每个Seed都从约77%升到99.5%。',
        '**n32三个Seed方向一致，但端点低估了中途破坏。** seed42/1234/2025分别有825/569/607张Loop4正确图在Loop5–12至少一次变错；其中238/30/193张在Loop12又回到正确，故这些暂时退化不会出现在端点VI中。',
        '**n128也有隐藏的短暂错误。** seed42在Loop4错误的705张图全部曾恢复，其中20张恢复后至少再错一次，最后仍错误的5张因此不是“从未恢复”；端点II与从未恢复不是一回事。',
        '**退化主要集中于更深的节点。** n32三个Seed的Distance=3分层退化率分别为42.84%、34.17%、33.97%，低Degree(1–4)分层约13.83%–17.00%。这是结构相关性，不是Degree导致退化的因果结论；Distance=4样本很少，完整分母保留。',
        '**机制结论：** n128改善与n32退化均表现为显式Parent状态变化；目前证据只能描述计算动力学中的恢复/破坏，不能证明模型检测错误后选择性修复。',
        'n128 seed42的1558个端点恢复节点在Loop4全部是仅Parent错误，Reach已正确；4→5一轮恢复1295个节点、504张图。这支持“继续更新Parent带来自然恢复”的行为描述，但不能排除普通重算。',
        '', '![D full trajectories](figures/07_D_full_loop_validity.png)', '',
        '![D error types](figures/08_D_error_types.png)', '',
        '![D strata](figures/09_D_regression_strata.png)', '']
    report=ROOT/'STATE_TRANSITION_ANALYSIS.md';old=report.read_text(encoding='utf-8');marker='## 关键解读补充'
    if marker in old:old=old[:old.index(marker)]
    report.write_text(old+'\n'+'\n'.join(intro),encoding='utf-8')
    more=['', '## 来源完整性与有限窗口说明', '',
          '正式manifest仍记录早期recovery_status=running、recovery_files=5，属于未刷新的汇总元数据；本次直接逐文件确认72份、1728条件及Recovery Plan hash一致，没有依赖该旧状态判断是否完成。各raw目录DONE文本为recovery，亦不单独作为正式轨迹完成凭据。',
          '24配置文件实际SHA256与原checkpoint manifest中的config hash完全一致；checkpoint路径/大小/mtime已读取，checkpoint二进制未重新hash或加载，本次没有新模型推理。',
          'RAW_FILE_FIELDS.csv记录所有正式NPZ字段、形状和dtype。SOURCE_MANIFEST.json记录所有输入hash及数据转换关系；source_snapshot.zip保留可复算原始预测、图数据字段和代码，checkpoint权重不包含在快照中。',
          '![Extra-loop zoom](figures/10_D_extra_loop_zoom.png)', '',
          '|n|Seed|Loop4–12严格二值period-2样式图数|Loop12正确但Loop11错误图数|',
          '|---:|---:|---:|---:|']
    for r in histories:
        if r['capacity']=='4L384' and r['group']=='D' and r['n'] in ['32','128']:
            more.append('|'+ '|'.join(r[k] for k in ['n','seed','period2_binary_pattern','final_valid_but_invalid_at11'])+'|')
    more+=['', 'period-2仅检查九轮二值序列每隔两轮相等且有变化，不等于完整Parent/Hidden周期。零严格周期样式也不排除不规则翻转。Loop12较Loop11刚变正确只能说明刚恢复，不能证明Loop13会错或会继续正确。']
    report.write_text(report.read_text(encoding='utf-8')+'\n'+'\n'.join(more)+'\n',encoding='utf-8')
    missing=[dict(dataset='formal',field='per-node parent/reach at loops0-3,5-11',status='not saved',recoverable_from_existing='No; adjacent aggregate counts do not identify nodes',impact='node first/sustained/transient recovery and node oscillation identities unavailable',required_if_extended='frozen-model inference exporting all loop states; no tuning'),
        dict(dataset='formal',field='loop13+ trajectory',status='not observed',recoverable_from_existing='No',impact='cannot establish future persistence of loop12 correctness',required_if_extended='predefined longer frozen rollout'),
        dict(dataset='original_recovery',field='per-graph paired validity and separate exclusion reasons',status='not saved',recoverable_from_existing='No',impact='graph IV/VV/VI/II and exclusions by cause unidentified',required_if_extended='frozen recovery export with mask and base/injected labels'),
        dict(dataset='pilot',field='pre-injection parent/reach tensors',status='not saved',recoverable_from_existing='natural validity labels available and match formal same-target loop4; raw tensors unavailable',impact='no claim of exact tensor reconstruction',required_if_extended='not needed for current metric audit')]
    write('MISSING_DATA_AUDIT.csv',missing)
    # Counts and denominators invariant checks, across all four units and datasets.
    for r in read('STATE_TRANSITION_COUNTS.csv'):
        iv,vv,vi,ii=(int(r[k]) for k in ['IV','VV','VI','II'])
        assert iv+vv+vi+ii==int(r['total'])
        for key,num,den in [('recovery_rate',iv,iv+ii),('retention_rate',vv,vv+vi),('regression_rate',vi,vv+vi)]:
            assert r[key]=='NA' if den==0 else abs(float(r[key])-num/den)<1e-12
    assert len(read('NODE_TRANSITIONS.csv'))==72 and len(read('GRAPH_TRANSITIONS.csv'))==72
    assert len(curves)==72*12*2 and len(read('RECOVERY_DENOMINATOR_AUDIT.csv'))==1728
    figures=sorted((ROOT/'figures').glob('*.png'))
    # Contact sheet is a QA artifact, not a replacement for full-resolution figures.
    canvas=Image.new('RGB',(1500,420*((len(figures)+2)//3)),'white');draw=ImageDraw.Draw(canvas)
    for i,p in enumerate(figures):
        im=Image.open(p);im.thumbnail((490,380));x=(i%3)*500+(500-im.width)//2;y=(i//3)*420+25
        canvas.paste(im,(x,y));draw.text(((i%3)*500+10,(i//3)*420+5),p.name,fill='black')
    canvas.save(ROOT/'FIGURE_QA_CONTACT_SHEET.png')
    validation=json.loads((ROOT/'VALIDATION.json').read_text());validation.update(recovery_condition_and_plan_hash_coverage=True,all_config_data_hashes_match=True,config_manifest_hashes_match=True,pilot_formal_pre_injection_labels_match=True,all_count_denominator_invariants_pass=True,figures=len(figures))
    (ROOT/'VALIDATION.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
    print('FINAL_CHECKS_PASSED',json.dumps(validation),flush=True)

if __name__=='__main__':main()
