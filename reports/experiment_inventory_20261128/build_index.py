"""Build a local documentation-only index from a read-only server snapshot."""
from pathlib import Path
from datetime import datetime,timedelta,timezone
import json,hashlib,zipfile
ROOT=Path(__file__).resolve().parent
LOCAL=ROOT.parents[1]
d=json.loads((ROOT/'REMOTE_SNAPSHOT.json').read_text(encoding='utf-8'))
REMOTE=d['root'];observed=datetime.fromisoformat(d['observed_at_utc']).astimezone(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S 北京时间')
def put(name,text):(ROOT/name).write_text(text+'\n',encoding='utf-8')
def link(p,label=None):return f'[{label or p.name}](<{p.resolve().as_posix()}>)'
sources={}
for rel,entry in d['documents'].items():
    p=ROOT/'source_reports'/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(entry['text'].encode('utf-8'));sources[rel]=p
def ref(rel,label):
    if rel in sources:return link(sources[rel],label)
    p=LOCAL/rel
    return link(p,label) if p.exists() else f'{label}：`{REMOTE}/{rel}`'
rows=[
('BFS-01','正式 2×2 训练与测试','已完成；24个运行具有 DONE','bfs_2x2_v1/scripts/train.py；scripts/evaluate.py','bfs_2x2_v1/reports/formal_test_v1','24模型；2容量×4组×3Seed；n32/64/128，每规模1024图；Loop4主预算、Loop12诊断'),
('BFS-02','人工污染 Recovery','已有完整独立汇总','bfs_2x2_v1/scripts/recovery_eval.py；reports/bfs_steering_v1/summarize_recovery.py','reports/bfs_steering_v1','72原始文件；报告记录24模型、1728条件；自然/教师起点与污染方式分开'),
('BFS-03','旧 Steering Pilot','已完成；弱证据','reports/bfs_steering_v1/steering_pilot.py','reports/bfs_steering_v1','4L384 A/B/C/D seed42；不要与三Seed机制研究合并'),
('BFS-04','Loop4→12 状态转移审计','已完成','bfs_2x2_v1/reports/state_transition_v1/analyze_transitions.py','bfs_2x2_v1/reports/state_transition_v1','自然继续计算，节点/整图/目标/链各用独立分母'),
('BFS-05','上一轮内部机制实验','已完成 Pilot；DAS/新Steering未执行','bfs_2x2_v1/reports/error_mechanism_v1/run_experiments.py；run_causal.py','bfs_2x2_v1/reports/error_mechanism_v1','C/D×3Seed×n32/n128；128评价图，因果子集8图；preliminary不是最终结果'),
('BFS-06','Phase8 Parent 更新机制','进行中；非最终结果','bfs_2x2_v1/reports/parent_update_mechanism_v1/run_phase8.py','bfs_2x2_v1/reports/parent_update_mechanism_v1','盘点时有3个n32 Pilot DONE、没有evaluation DONE、没有最终结论报告；主任务仍在运行'),
('DFS-01','早期 DFS 训练','6个未完成历史运行','dfs_2x2_v1/scripts/train.py','dfs_2x2_v1/runs/2L256_{A,B}_seed{42,1234,2025}','存在checkpoint但均无DONE；不能作为24模型正式完成结果'),
('DFS-02','稳定版重新排队批次','等待空闲GPU；24待运行、0运行','dfs_2x2_v1/reports/continue_20261127/continue_queue_any_gpu.py','dfs_2x2_v1/runs/stable_20261127','盘点时目录为空；60项测试通过、0失败；新旧批次必须分开'),
('INS-01','插入排序旧 A_seed42 评测恢复','已完成，结果为负','insertion_sort/reports/insertion_sort_v1/eval_recovery/evaluate_existing.py','insertion_sort/reports/insertion_sort_v1/eval_recovery','n32/64/128均未产生合法完整链，排序成功率0；有放回抽样，不是1024独立样本'),
('INS-02','插入排序 A1–A4 协议消融','已有独立报告','insertion_sort/reports/insertion_sort_v1/protocol_ablation_v2/run_protocol_ablation.py','insertion_sort/reports/insertion_sort_v1/protocol_ablation_v2','初态与Hidden反馈协议不同；不得与旧主评测混表'),
('INS-03','插入排序 v2 TF / SS-Rollout','仅Smoke与5步试跑；正式训练未开始','insertion_sort/v2/train_a_rollout.py','insertion_sort/reports/insertion_sort_v2','正式两组指标NA；_trial不是正式权重；参考A4复算不代表新训练')]
catalog=[dict(zip(['id','experiment','status','code','results','scope'],r)) for r in rows]
(ROOT/'EXPERIMENT_CATALOG.json').write_text(json.dumps(dict(observed_at=observed,remote_root=REMOTE,experiments=catalog),ensure_ascii=False,indent=2),encoding='utf-8')
table='|编号|实验|盘点状态|结果目录（服务器根目录下）|\n|---|---|---|---|\n'+'\n'.join(f'|{r[0]}|{r[1]}|{r[2]}|`{r[4]}`|' for r in rows)
put('README.md',f'''# 实验代码与结果：统一入口

盘点时间：**{observed}**。这是一次文档整理，不是新实验或结果重算。服务器只读，本地新增本目录；没有移动、删除、重命名原文件，没有启动任务或改变队列。

服务器工作根目录：`{REMOTE}`。

本地工作目录：`{LOCAL.as_posix()}`。本地并非服务器完整镜像：部分正式代码与结果只在服务器。`source_reports/` 是本次读取的报告副本，原文保留、来源与SHA256见REMOTE_SNAPSHOT.json；原报告中的旧路径、旧进度不自动变成当前事实。

## 从哪里看

- {link(ROOT/'RESULTS_OVERVIEW.md','看各实验完成了什么、发现了什么')}
- {link(ROOT/'CODE_MAP.md','找训练、评测、语义验证和分析代码')}
- {link(ROOT/'RUN_REGISTER.md','核对模型运行、checkpoint和DONE状态')}
- {link(ROOT/'VERSION_BOUNDARIES.md','辨认旧版本、试跑与进行中的实验')}
- {link(ROOT/'FILE_INDEX.md','检索本次核对的331个代码/配置/报告文件')}

## 实验台账

{table}

## 阅读顺序

先看正式测试，再看 Recovery，再看状态转移，最后看机制实验；Phase8暂时只读协议与状态，不使用未完成数据作结论。DFS先区分早期checkpoint和stable批次。插入排序先看v1主评测，再看协议消融，最后看尚未正式训练的v2。

## 边界

这份索引确认文件存在、运行标记和报告内容，不重新验证所有checkpoint内容或重新计算指标。没有读取大权重，也没有复制原始大数据。报告数值标明来源；活动目录只是时间点快照，可能在主任务继续运行后变化。
''')
put('CODE_MAP.md',f'''# 代码地图

所有服务器路径均相对于 `{REMOTE}`。新读者不要从根目录散落的历史脚本推断当前正式入口。

|任务|训练/模型|数据、语义、污染与反馈|评测与汇总|
|---|---|---|---|
|BFS 正式2×2|`bfs_2x2_v1/scripts/train.py`；`models/looped_bfs.py`；`configs/`|`bfs_2x2_v1/core/data.py`、`core/semantics.py`；`models/rollout.py`、`models/corruption.py`|`scripts/evaluate.py`、`scripts/recovery_eval.py`、`scripts/summarize.py`|
|DFS 当前实现|`dfs_2x2_v1/scripts/train.py`；`core/model.py`；`configs/`|`dfs_2x2_v1/core/rollout.py`、`core/state.py`、`core/corruption.py`、`core/semantics.py`；`data/`|`scripts/evaluate.py`、`scripts/recovery_eval.py`；活动队列在`reports/continue_20261127/`|
|插入排序历史模型|`insertion_sort/train_insertion.py`、`encoder_config.py`|按原CLRS字段解释；pred是前驱指针，不是排列；原模型i/j输出域修复在独立评测中|`insertion_sort/reports/insertion_sort_v1/eval_recovery/evaluate_existing.py`|
|插入排序协议消融|复用历史A_seed42权重|`insertion_sort/reports/insertion_sort_v1/protocol_ablation_v2/protocol_implementation_audit.md`|同目录`run_protocol_ablation.py`|
|插入排序v2|`insertion_sort/v2/train_a_rollout.py`|`insertion_sort/v2/protocol_metrics.py`；配置见`reports/insertion_sort_v2/experiment_config.json`|同入口与同报告目录；正式训练未开始|

## BFS 分析代码和结果配对

|阶段|代码|输出入口|
|---|---|---|
|Recovery完整汇总|`reports/bfs_steering_v1/summarize_recovery.py`、`enrich_recovery.py`|`RECOVERY_FINAL_SUMMARY.md`与`RECOVERY_ALL_CONDITIONS.csv`|
|旧Steering Pilot|`reports/bfs_steering_v1/steering_pilot.py`|`STEERING_PILOT_REPORT.md`、`STEERING_RESULTS.csv`、`STEERING_CONTROLS.csv`|
|状态转移|`bfs_2x2_v1/reports/state_transition_v1/collect_snapshot.py`、`analyze_transitions.py`、`finish_audit.py`|`STATE_TRANSITION_ANALYSIS.md`与NODE/GRAPH_TRANSITIONS.csv|
|上一轮机制实验|`error_mechanism_v1/run_experiments.py`、`run_causal.py`、`run_first_correct_freeze.py`|`FINAL_MECHANISM_ANALYSIS.md`；复现顺序见`REPRODUCE.md`|
|上一轮统计|`error_mechanism_v1/analyze_probes.py`、`analyze_results.py`、`analyze_transfer.py`、`summarize_probes.py`|Probe、因果、复用CSV；`figures/`|
|Phase8（进行中）|`parent_update_mechanism_v1/run_phase8.py`、`phase8_runtime.py`、`causal_runtime.py`|`PROTOCOL.md`、`raw/`、`gates/`、`logs/`；不是已完成报告|

上表error_mechanism_v1与parent_update_mechanism_v1均位于`bfs_2x2_v1/reports/`。完整已核对的实际文件名见FILE_INDEX.md。这里只提供导航，不给自动启动命令，避免与运行中的队列重复。
''')
put('RESULTS_OVERVIEW.md',f'''# 实验结果概览

截至 {observed}。这里整理已有证据，不重新计算指标，不合并不同实验的分母。

## BFS：结果最完整

**正式模型**：实际查到24个正式运行均有DONE；正式测试原始文件有72个graphs.npz与72个loops.json。2L256/4L384、A/B/C/D、三个Seed分别统计。A/B为离散反馈，C/D为连续反馈；B/D有纠错训练。

报告入口：{ref('bfs_2x2_v1/reports/formal_test_v1/FINAL_RESEARCH_REPORT.md','正式研究报告（本次只读副本）')}。其中“Recovery仍在运行”的文字是早期状态，Recovery当前以稍后的独立汇总为准。

**Recovery**：{ref('reports/bfs_steering_v1/RECOVERY_FINAL_SUMMARY.md','完整Recovery汇总')}记录72/72文件、24模型、1728条件、24个零eligible条件（率为NA）。自然起点、教师起点、Parent/Reach/Joint污染不能混为一个恢复率。

**自然状态转移**：{ref('bfs_2x2_v1/reports/state_transition_v1/STATE_TRANSITION_ANALYSIS.md','状态转移报告')}。4L384 D的n32三Seed合计1540张起初正确图退化；n128合计703张错误图恢复、9张正确图退化，改善主要来自seed42。整图准确率净增长不意味着所有个体都改善。

**机制Pilot**：{ref('bfs_2x2_v1/reports/error_mechanism_v1/FINAL_MECHANISM_ANALYSIS.md','机制总报告')}。C/D×三Seed×两规模，128图表征评价、8图因果小试。开发集选出的Hidden+基线在12组最终评价中11组AUROC下降；尚未证明主动错误检测。DAS与新因果Steering未执行是门槛未满足，不是测得零效果。

**Phase8**：正在运行。盘点时有C组三Seed的n32 Pilot DONE，尚无evaluation DONE和最终结论报告。主任务继续写入中，本索引没有评估或修改这些结果。

## DFS：代码准备与训练进度分开

历史目录有6个2L256 A/B checkpoint运行，均无DONE；最后记录的step为824–2260，不能代表完成正式训练。详见RUN_REGISTER.md。

新的`stable_20261127`目录为空；最新队列记录pending=24、running={{}}，表示新批次仍在等待空闲GPU。{ref('dfs_2x2_v1/reports/continue_20261127/verified_tests.json','60项测试记录')}为60通过、0失败；这是代码验证，不是模型性能。旧DFS审计中“没有checkpoint”的描述已过时。

因此现在不能给出完整DFS 2×2性能对比，也不能用旧训练loss推断泛化或自纠错能力。

## 插入排序：已完成诊断，正式改进训练未开始

{ref('insertion_sort/reports/insertion_sort_v1/eval_recovery/evaluation_report.md','v1评测恢复报告')}：已有A_seed42在原自由递归协议加必要位置域修复后，n32/64/128排序成功率均为0，均无合法完整链。n32教师强制单步前驱准确率98.4786%不等于最终排序成功率。测试存在重复输入，1024条记录不能写成1024个独立样本。

{ref('insertion_sort/reports/insertion_sort_v1/protocol_ablation_v2/evaluation_report.md','A1–A4协议消融报告')}：用于区分CLRS初态与Hidden反馈差异，和v1主结果属于不同协议。

{ref('insertion_sort/reports/insertion_sort_v2/training_report.md','v2训练报告')}与{ref('insertion_sort/reports/insertion_sort_v2/evaluation_report.md','v2评测报告')}：A-TF-Continue、A-SS-Rollout没有正式训练权重，仅Smoke和5步试跑。A4参考复算n32前驱准确率19.7784%，排序成功仍为0；这不是新训练的成绩。新两组性能必须记NA。

## 不应混用的数值

1. 自然循环恢复与人工注入恢复。
2. 节点/目标正确率与整图Semantic FS。
3. Exact匹配与语义合法替代Parent。
4. 前驱字段准确率与完整排序成功率。
5. 训练loss、单步教师强制准确率与自由递归测试成功率。
6. Smoke/试跑/历史未完成checkpoint与正式完成模型。
7. 三个训练Seed与同一模型内的多张图。
''')
runlines=['# 模型运行登记',f'\n只读快照：{observed}。checkpoint这里只核对文件存在和大小，没有读取权重、核对epoch或重新评测。DONE缺失统一视为未确认完成，不凭last.pt存在判断成功。','\n|运行|DONE|FAILED|checkpoint|最新记录|','|---|---|---|---|---|']
for r in d['runs']:
    progress='未解析/无metrics.jsonl'
    if r.get('metrics.jsonl_tail'):
        try:
            a=json.loads(r['metrics.jsonl_tail'][-1]);progress=f"event={a.get('event','NA')}; epoch={a.get('epoch','NA')}; step={a.get('global_step','NA')}"
        except Exception:progress='详见REMOTE_SNAPSHOT.json'
    ck='; '.join(Path(c['path']).name+f" ({c['bytes']/2**20:.1f} MiB)" for c in r['checkpoints'])
    runlines.append(f"|`{r['run']}`|{r['done']}|{r['failed']}|{ck}|{progress}|")
runlines+=['','DFS stable批次：目录为空，待运行24，当前运行0。插入排序v2只有_trial目录，不纳入上表正式模型登记。','','## 活动队列日志快照','```json',*d['dfs_queue_tail'],'```']
put('RUN_REGISTER.md','\n'.join(runlines))
put('VERSION_BOUNDARIES.md','''# 版本和历史边界

本次仅新增索引与报告只读副本；不做物理搬迁。已有代码有跨目录导入和固定路径，活动任务可能正在读取，目录重排需要另行明确范围后再做。

|容易混淆的入口|实际含义|当前应使用什么|
|---|---|---|
|根目录CURRENT_BFS_README.md|2026-11-23前后历史入口，指向旧new/路径和早期A/B/C实验|正式2×2看bfs_2x2_v1/；路径以本次核实sdd仓库为准|
|formal_test_v1/FINAL_RESEARCH_REPORT.md中的“Recovery还在跑”|正式测试报告写作时的旧进度|Recovery完成状态以reports/bfs_steering_v1/RECOVERY_FINAL_SUMMARY.md为准|
|error_mechanism_v1/preliminary/|已被修正的探索性Probe输出|最终ERROR_PROBE_RESULTS.csv与probe_parts；不要将preliminary混入统计|
|parent_update_mechanism_v1/raw/|正在生成的Phase8中间结果|等待主任务正式报告与完成标记；本索引不替它下结论|
|dfs_2x2_v1/reports/DFS_AUDIT.md中的“没有checkpoint”|早期审计的历史状态|目前6个早期运行有checkpoint但无DONE；stable批次另计|
|dfs_2x2_v1/models/dfs_rollout.py|历史教师锚定窗口实现|当前训练入口及core/rollout.py；不要只看旧文件推断当前协议|
|dfs_2x2_v1/runs/与runs/stable_20261127/|不同训练批次|配置、完成状态和结果分开记录|
|insertion_sort/reports/insertion_sort_v2/|包含旧模型参考复算、Smoke和5步试跑|不是新两组正式训练结果；新组仍NA|
|README中的建议或旧实验组名|并非实际完成情况；历史插排组别定义也未必等同BFS2×2|以每个版本实际配置、checkpoint元数据和结果报告为准|

## 后续新增实验的登记方式

每个独立实验保留：协议、实际代码入口、配置与Seed、数据划分、checkpoint来源、原始结果、分析脚本、最终报告、完成/失败状态。新版本新增目录和索引记录，不把旧版数字静默替换。当前索引已将这些入口连接起来，但没有把缺失记录补造成存在。
''')
put('FILE_INDEX.md','# 实际文件索引\n\n来自REMOTE_SNAPSHOT.json；服务器根目录：`'+REMOTE+'`。本表有选择地列出代码、配置与顶层报告，不是全仓库备份。文件存在不代表实验完成。\n\n|相对路径|字节|最后修改UTC|\n|---|---:|---|\n'+'\n'.join(f"|`{f['path']}`|{f['bytes']}|{f['mtime_utc']}|" for f in sorted(d['files'],key=lambda x:x['path'])))
# Verify source-report copies exactly match read-only snapshot hashes.
for rel,p in sources.items():assert hashlib.sha256(p.read_bytes()).hexdigest()==d['documents'][rel]['sha256']
assert sum(x['done'] for x in d['runs'] if x['run'].startswith('bfs_2x2_v1/'))==24
assert len([x for x in d['runs'] if x['run'].startswith('dfs_2x2_v1/')])==6
files=sorted(p for p in ROOT.rglob('*') if p.is_file() and p.name not in ['MANIFEST.json','EXPERIMENT_INDEX.zip'] and '__pycache__' not in p.parts)
manifest=dict(observed_at=observed,remote_root=REMOTE,remote_mutations=False,source_moves=False,scope='BFS DFS insertion-sort index; no new experiments',files=[dict(path=p.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files])
(ROOT/'MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
with zipfile.ZipFile(ROOT/'EXPERIMENT_INDEX.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in files+[ROOT/'MANIFEST.json']:z.write(p,p.relative_to(ROOT))
print('INDEX_CREATED',len(catalog),'experiments',len(d['files']),'source entries',len(sources),'report snapshots')
print(ROOT/'README.md')
