from pathlib import Path
import hashlib,json,zipfile
import pandas as pd
ROOT=Path(__file__).resolve().parent
required=['PARENT_CAUSAL_DEPENDENCE.md','ERROR_CONDITIONAL_UPDATE.md','ORACLE_VS_LEARNED_GATE.md','CAUSAL_INTERVENTIONS.csv','RECOVERY_RETENTION.csv','FINAL_MECHANISM_CONCLUSION.md','PROTOCOL_FREEZE.json','INDEPENDENT_RESULT_AUDIT.json']
for name in required:assert (ROOT/name).exists(),name
assert len(list((ROOT/'raw').glob('*_pilot_DONE.json')))==12
assert len(list((ROOT/'raw').glob('*_evaluation_DONE.json')))==12
assert len(json.loads((ROOT/'INDEPENDENT_RESULT_AUDIT.json').read_text()))==48
for p in (ROOT/'raw').glob('*_DONE.json'):assert json.loads(p.read_text())['weights_unchanged']
freeze=json.loads((ROOT/'PROTOCOL_FREEZE.json').read_text())
for name,sha in freeze['frozen_files'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha,('changed after freeze',name)
d=pd.read_csv(ROOT/'CAUSAL_INTERVENTIONS.csv');assert d.loc[d.denominator==0,'rate'].isna().all();assert d[d.split=='evaluation'].groupby(['group','seed','n']).ngroups==12
paths=sorted(p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.zip' and p.name not in ['MANIFEST.json','CHECKSUMS.sha256'] and not p.name.endswith('.download'))
records=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths]
manifest=dict(title='BFS Phase8 Parent correctness and state updates',models=[f'4L384_{g}_seed{s}' for g in ['C','D'] for s in [42,1234,2025]],sizes=[32,128],graphs_per_size=dict(fit=64,pilot_development=32,final_evaluation=32),graph_family_unit=True,seed_repeats=3,raw_files_AB=24,raw_files_C=24,backbone_updates=False,learned_gate='external logistic classifier of observed input/state features',oracle='external ground-truth Parent-validity diagnostic',gpu_used=False,dfs_modified=False,files=records)
(ROOT/'MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
lines=[f"{r['sha256']}  {r['path']}" for r in records]+[hashlib.sha256((ROOT/'MANIFEST.json').read_bytes()).hexdigest()+'  MANIFEST.json'];(ROOT/'CHECKSUMS.sha256').write_text('\n'.join(lines)+'\n')
with zipfile.ZipFile(ROOT/'PHASE8_REPORTS.zip','w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
    for p in paths+[ROOT/'MANIFEST.json',ROOT/'CHECKSUMS.sha256']:
        if p.relative_to(ROOT).parts[0] not in ['raw','data']:z.write(p,p.relative_to(ROOT))
print('PACKAGED',len(records),'checksummed files',round((ROOT/'PHASE8_REPORTS.zip').stat().st_size/2**20,1),'MiB report archive',flush=True)
