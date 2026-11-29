import hashlib,json,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
required=['STATE_TRANSITION_COUNTS.csv','NODE_TRANSITIONS.csv','GRAPH_TRANSITIONS.csv','LOOP_TRANSITION_CURVES.csv','RECOVERY_DENOMINATOR_AUDIT.csv','STEERING_100_PERCENT_AUDIT.md','CAPACITY_GROUP_SEED_COMPARISON.csv','ERROR_TYPE_BREAKDOWN.csv','STATE_TRANSITION_ANALYSIS.md','SELF_CORRECTION_EVIDENCE.md']
assert all((ROOT/n).stat().st_size>0 for n in required)
assert len(list((ROOT/'figures').glob('*.png')))>=6
files=[p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in ['STATE_TRANSITION_DELIVERABLES.zip','DELIVERABLE_SHA256.json','REMOTE_DELIVERY_VERIFICATION.json']]
hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
(ROOT/'DELIVERABLE_SHA256.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
files.append(ROOT/'DELIVERABLE_SHA256.json')
dest=ROOT/'STATE_TRANSITION_DELIVERABLES.zip'
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
    for p in files:z.write(p,p.relative_to(ROOT).as_posix())
with zipfile.ZipFile(dest) as z:
    assert z.testzip() is None
    for name,digest in hashes.items():assert hashlib.sha256(z.read(name)).hexdigest()==digest
print('PACKAGE_VERIFIED',len(files),'files',dest.stat().st_size,'bytes','sha256',hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)
