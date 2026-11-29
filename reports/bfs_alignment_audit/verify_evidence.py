"""Validate audit artifacts and record their hashes; does not access production."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED = {
    'clrs_bfs_aligned.py': '2199685d382df5efe67a43506d5a9d2cc4e98a21e393e65364eff8cef97fa9a0',
    'clrs_bfs_v2.py': 'b7a2fe83f08477e77adfd086bbc2078829ce33385532ad09c64c71e48b7a5525',
    'clrs_bfs_scale.py': '2dcedb514bb088d02a002d4e348979711e90cc99136b5e48406eaef22486c28e',
}
for name, digest in EXPECTED.items():
    assert hashlib.sha256((ROOT/'sources'/name).read_bytes()).hexdigest() == digest
dist = json.loads((ROOT/'distribution.json').read_text())
assert sum(r['count'] for r in dist) == 54072
for r in dist:
    for key in ['hint_distance_mismatch', 'bad_parent', 'bad_terminal', 'directed_asymmetry']:
        assert r['counts'][key] == 0
diagnostics = json.loads((ROOT/'checkpoint_diagnostics.json').read_text())
assert {(r['seed'], r['n']) for r in diagnostics} == {
    (s, n) for s in [42,1234,2025] for n in [32,64,128]
}
assert all(r['samples'] == 64 for r in diagnostics)
for r in diagnostics:
    if r['n'] == 128:
        assert r['metrics']['d+1']['fully_exact'] == 0
        assert r['metrics']['d+1']['fully_legal'] == 0
json.loads((ROOT/'current_summary.json').read_text())
for line in (ROOT/'status_snapshot.jsonl').read_text().splitlines():
    json.loads(line)
manifest = {}
for path in sorted(ROOT.rglob('*')):
    if path.is_file() and path.name != 'evidence_manifest.json' and '__pycache__' not in path.parts:
        manifest[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
(ROOT/'evidence_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
print('EVIDENCE_PASS: source hashes, 54072 graphs, 9 checkpoint diagnostics, JSON syntax')
