from pathlib import Path
import json,hashlib,zipfile,platform
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
required=['PAPER_METHOD_MAPPING.md','MODEL_CAUSAL_GRAPH.md','HOOK_VALIDATION.md','COUNTERFACTUAL_DATA_AUDIT.md','EXPERIMENT_PROTOCOL.md','STATE_PAIRS_MANIFEST.csv','ERROR_PROBE_RESULTS.csv','INTERCHANGE_RESULTS.csv','PATH_PATCHING_RESULTS.csv','STATE_REUSE_RESULTS.csv','CAUSAL_STEERING_RESULTS.csv','ERROR_REPRESENTATION_REPORT.md','RECALCULATION_VS_DETECTION.md','COMPUTE_RETAIN_REUSE_REPORT.md','SELECTIVE_UPDATE_REPORT.md','FINAL_MECHANISM_ANALYSIS.md','REPRODUCE.md']
for name in required:assert (ROOT/name).is_file(),name
for stage in ['representation','causal']:
    files=list((ROOT/'raw').glob('*_'+stage+'_DONE.json'));assert len(files)==6,(stage,len(files))
    assert all(json.loads(p.read_text())['weights_unchanged'] for p in files)
assert len(list((ROOT/'raw').glob('*_prior.npz')))==36
assert len(list((ROOT/'raw').glob('*_true_first_freeze.npz')))==12
assert len(list((ROOT/'probe_parts').glob('*.csv')))==12
assert len(list((ROOT/'probe_parts').glob('*.meta.json')))==12
assert all(json.loads(p.read_text())['analysis_version']=='v2_true_previous_change' for p in (ROOT/'probe_parts').glob('*.meta.json'))
assert len(list((ROOT/'figures').glob('*.png')))>=7
probe=pd.read_csv(ROOT/'ERROR_PROBE_RESULTS.csv');assert len(probe.groupby(['group','seed','n']))==12
assert set(pd.read_csv(ROOT/'CAUSAL_STEERING_RESULTS.csv').status)=={'not_executed'}
excluded={'CHECKSUMS.sha256','MANIFEST.json','DELIVERY.zip','analysis_delivery.zip'}
files=sorted(p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in excluded and not p.name.endswith('.download'))
records=[]
for p in files:
    h=hashlib.sha256(p.read_bytes()).hexdigest();records.append(dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=h,authoritative='preliminary' not in p.parts))
manifest=dict(task='Frozen BFS causal mechanism pilot',root=str(ROOT),remote_root='/nfs-data/sdd/cuiyuehan/loop_self_correction/algorithmic-generalization-transformer-architectures/bfs_2x2_v1/reports/error_mechanism_v1',models=[f'4L384_{g}_seed{s}' for g in 'CD' for s in [42,1234,2025]],graph_sizes=[32,128],graphs_per_size=dict(fit=64,development=32,evaluation=128),variants_per_graph=7,causal_graphs_per_model_size=8,causal_conditions_per_model_size=104,backbone_training=False,DAS='not_executed_causal_gate_not_established',steering='not_executed_causal_gate_not_established',probe_previous_change='corrected via independent _prior.npz replay before final fitting',old_exploratory_outputs='preliminary/; not authoritative, excluded from final selection',files=records)
(ROOT/'MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
hashes=[f"{r['sha256']}  {r['path']}" for r in records];hashes.append(hashlib.sha256((ROOT/'MANIFEST.json').read_bytes()).hexdigest()+'  MANIFEST.json');(ROOT/'CHECKSUMS.sha256').write_text('\n'.join(hashes)+'\n',encoding='utf-8')
for line in hashes:
    h,name=line.split('  ',1);assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h
with zipfile.ZipFile(ROOT/'DELIVERY.zip','w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
    for p in files+[ROOT/'MANIFEST.json',ROOT/'CHECKSUMS.sha256']:z.write(p,p.relative_to(ROOT))
with zipfile.ZipFile(ROOT/'analysis_delivery.zip','w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
    for p in files+[ROOT/'MANIFEST.json',ROOT/'CHECKSUMS.sha256']:
        if not p.relative_to(ROOT).parts[0] in ['raw','data']:z.write(p,p.relative_to(ROOT))
print('PACKAGED',len(records),'files',round((ROOT/'DELIVERY.zip').stat().st_size/2**20,1),'MiB',flush=True)
