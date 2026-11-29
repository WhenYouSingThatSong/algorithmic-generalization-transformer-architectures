"""Read-only bounded inventory; emits JSON, never writes on the server."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib
ROOT=Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/algorithmic-generalization-transformer-architectures')
def tail(p,limit=4096):
    with p.open('rb') as f:
        f.seek(max(0,p.stat().st_size-limit));return f.read().decode('utf-8',errors='replace').splitlines()[-3:]
def record(p):
    s=p.stat();return dict(path=p.relative_to(ROOT).as_posix(),bytes=s.st_size,mtime_utc=datetime.fromtimestamp(s.st_mtime,timezone.utc).isoformat())
records=[];documents={};errors=[]
code_roots=['bfs_2x2_v1/models','bfs_2x2_v1/core','bfs_2x2_v1/scripts','bfs_2x2_v1/configs','dfs_2x2_v1/models','dfs_2x2_v1/core','dfs_2x2_v1/scripts','dfs_2x2_v1/configs','dfs_2x2_v1/data','insertion_sort/v2']
for rel in code_roots:
    for p in sorted((ROOT/rel).rglob('*')):
        if p.is_file() and p.suffix in ['.py','.yaml','.yml','.json'] and '__pycache__' not in p.parts:records.append(record(p))
for name in ['train_insertion.py','encoder_config.py','run_insertion_queue.py']:
    p=ROOT/'insertion_sort'/name
    if p.exists():records.append(record(p))
report_roots=['bfs_2x2_v1/reports/formal_test_v1','reports/bfs_steering_v1','bfs_2x2_v1/reports/state_transition_v1','bfs_2x2_v1/reports/error_mechanism_v1','bfs_2x2_v1/reports/parent_update_mechanism_v1','reports/bfs_phase5','reports/bfs_phase6','dfs_2x2_v1/reports','dfs_2x2_v1/reports/continue_20261127','insertion_sort/reports/insertion_sort_v1/eval_recovery','insertion_sort/reports/insertion_sort_v1/protocol_ablation_v2','insertion_sort/reports/insertion_sort_v2']
for rel in report_roots:
    p=ROOT/rel
    if not p.exists():errors.append(dict(path=rel,error='missing'));continue
    for f in sorted(p.iterdir()):
        if f.is_file() and f.suffix in ['.md','.csv','.json','.py','.yaml','.sha256']:records.append(record(f))
selected=['bfs_2x2_v1/reports/formal_test_v1/FINAL_RESEARCH_REPORT.md','reports/bfs_steering_v1/RECOVERY_FINAL_SUMMARY.md','bfs_2x2_v1/reports/error_mechanism_v1/FINAL_MECHANISM_ANALYSIS.md','insertion_sort/reports/insertion_sort_v1/eval_recovery/evaluation_report.md','insertion_sort/reports/insertion_sort_v1/protocol_ablation_v2/evaluation_report.md','insertion_sort/reports/insertion_sort_v2/training_report.md','insertion_sort/reports/insertion_sort_v2/evaluation_report.md','dfs_2x2_v1/reports/continue_20261127/any_gpu_launch.json','dfs_2x2_v1/reports/continue_20261127/verified_tests.json']
for rel in selected:
    p=ROOT/rel
    if p.exists():
        data=p.read_bytes();documents[rel]=dict(text=data.decode('utf-8'),sha256=hashlib.sha256(data).hexdigest())
runs=[]
for rel in ['bfs_2x2_v1/runs','dfs_2x2_v1/runs','dfs_2x2_v1/runs/stable_20261127','insertion_sort/runs/insertion_sort_v1','insertion_sort/runs/insertion_sort_v2']:
    base=ROOT/rel
    if not base.exists():continue
    for p in sorted(base.iterdir()):
        if not p.is_dir() or not (p/'config.json').exists() and not any(p.glob('*.pt')):continue
        x=dict(run=p.relative_to(ROOT).as_posix(),done=(p/'DONE').exists(),failed=(p/'FAILED').exists(),checkpoints=[record(f) for f in sorted(p.glob('*.pt'))])
        for name in ['metrics.jsonl','console.log']:
            if (p/name).exists():x[name+'_tail']=tail(p/name)
        runs.append(x)
queue=ROOT/'dfs_2x2_v1/reports/continue_20261127/queue_any_gpu.log'
phase8=ROOT/'bfs_2x2_v1/reports/parent_update_mechanism_v1'
phase8_status=dict(pilot_markers=[p.name for p in sorted((phase8/'raw').glob('*pilot_DONE.json'))],evaluation_markers=[p.name for p in sorted((phase8/'raw').glob('*evaluation_DONE.json'))],final_report_exists=(phase8/'FINAL_MECHANISM_CONCLUSION.md').exists())
formal=ROOT/'bfs_2x2_v1/reports/formal_test_v1/raw'
out=dict(observed_at_utc=datetime.now(timezone.utc).isoformat(),root=str(ROOT),files=list({x['path']:x for x in records}.values()),documents=documents,runs=runs,dfs_queue_tail=tail(queue) if queue.exists() else [],dfs_stable_entries=[p.name for p in (ROOT/'dfs_2x2_v1/runs/stable_20261127').iterdir()],phase8=phase8_status,formal_graph_files=len(list(formal.glob('*/*graphs.npz'))),formal_loop_files=len(list(formal.glob('*/*loops.json'))),errors=errors)
print(json.dumps(out,ensure_ascii=False))
