"""Explicit obsolete-artifact cleanup authorized 2026-11-23; protected current runs."""
from pathlib import Path
import json,hashlib,shutil,os
R=Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/new').resolve()
O=R/'reports/cleanup_20261123';O.mkdir(exist_ok=False)
names=['deep_parent_audit.py','deep_parent_audit_gpu.py','deep_parent_audit_v2.py','summarize_deep.py']
targets=[R/'reports'/n for n in names]+[R/'check_plot.py',R/'runs/bfs_v2_n8',R/'runs/bfs_scale_v1_n16',R/'reports/bfs_analysis_abc/deep_v2',R/'reports/bfs_phase3_v1',R/'reports/phase3_analyze.py',R/'archive/cleanup_20261122']
targets+=list((R/'checkpoints').glob('clrs_*.pt'))
# Protect the exact paths current evaluation and active training use.
protected=[R/'runs/bfs_paper_aligned_v1',R/'runs/bfs_paper_aligned_data',R/'runs/bfs_phase2_v1',R/'runs/insertion_sort_v1',R/'reports/bfs_analysis_abc/deep_v3',R/'reports/bfs_phase3_v2',R/'reports/bfs_phase5',R/'reports/bfs_phase6']
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(8*1024*1024),b''):h.update(c)
 return h.hexdigest()
keepers=list((R/'runs/bfs_paper_aligned_v1').glob('*/last.pt'))+list((R/'runs/bfs_paper_aligned_data').glob('test_n*.pt'))
assert len(keepers)==12
before={str(p):sha(p) for p in keepers}
records=[]
for p in targets:
 if not p.exists():continue
 assert not p.is_symlink() and p.resolve().is_relative_to(R) and p.resolve()!=R
 assert all(not p.resolve().is_relative_to(q) and not q.is_relative_to(p.resolve()) for q in protected)
 files=[p] if p.is_file() else [f for f in p.rglob('*') if f.is_file()]
 assert not any(f.is_symlink() for f in files)
 records.append(dict(path=str(p),bytes=sum(f.stat().st_size for f in files),files=[dict(path=str(f.relative_to(R)),bytes=f.stat().st_size,sha256=sha(f)) for f in files]))
# Inspect running command lines without exposing them; fail on direct target use.
for proc in Path('/proc').iterdir():
 if not proc.name.isdigit():continue
 try:
  if proc.stat().st_uid!=os.getuid():continue
  args=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
 except (PermissionError,FileNotFoundError,ProcessLookupError):continue
 if 'python' in args and int(proc.name)!=os.getpid():
  assert not any(x['path'] in args for x in records),'target used by active process'
(O/'manifest.json').write_text(json.dumps(records,indent=2))
for rec in records:
 p=Path(rec['path'])
 if p.is_dir():shutil.rmtree(p)
 else:p.unlink()
assert all(not Path(x['path']).exists() for x in records)
assert all(sha(Path(p))==h for p,h in before.items())
result=dict(deleted_targets=len(records),deleted_files=sum(len(x['files']) for x in records),logical_bytes=sum(x['bytes'] for x in records),protected_checkpoint_and_test_hashes_unchanged=True)
(O/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
