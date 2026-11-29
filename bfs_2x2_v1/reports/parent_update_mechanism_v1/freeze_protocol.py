from pathlib import Path
import hashlib,json,datetime
ROOT=Path(__file__).resolve().parent
markers=list((ROOT/'raw').glob('*_pilot_DONE.json'));assert len(markers)==12
assert all(json.loads(p.read_text())['weights_unchanged'] for p in markers)
checks=json.loads((ROOT/'INDEPENDENT_RESULT_AUDIT.json').read_text());assert sum('_pilot_' in r['source'] for r in checks)==24
assert not list((ROOT/'raw').glob('*_evaluation_*.npz')),'evaluation already accessed before freeze'
gates=list((ROOT/'gates').glob('*.json'));assert len(gates)==12
files=[ROOT/n for n in ['PROTOCOL.md','run_phase8.py','phase8_runtime.py','causal_runtime.py']]+gates+list((ROOT/'data').glob('*.npz'))
freeze=dict(frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),pilot_cohorts=12,pilot_graphs_per_size=32,independent_pilot_audits=24,criterion='numerical/semantic/cache invariants passed; no outcome-based change to experimental standard',evaluation_graphs_per_size=32,backbone_training=False,thresholds={p.stem:json.loads(p.read_text())['threshold'] for p in gates},frozen_files={str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
out=ROOT/'PROTOCOL_FREEZE.json';assert not out.exists();out.write_text(json.dumps(freeze,indent=2),encoding='utf-8');print('PROTOCOL_FROZEN',len(files),'file hashes',flush=True)
