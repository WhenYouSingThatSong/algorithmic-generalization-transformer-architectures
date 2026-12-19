"""Create or check a manifest for the execution side, excluding the independent review."""
from pathlib import Path
import json,sys,hashlib
r=Path(__file__).parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
server={'common.py':'eee6bf222de04651e53d0d593eff48c12ba0d3bbc5ccd8f58a95374186837364',
        'survey.py':'245f04080b79f9be7ebf6b4346ae272ba54ae5d95a48b760a825ca42f7645381',
        'frozen2.py':'5ab1dc154b123da468003111c58bc1c875c7b7f36952e7b7ec32d9fd975ed1ae',
        'natural.py':'27bbe56a43073b5eb2aa7fdcc22709d5740db19fce1ca88d30ab6ad4e8ec3294',
        'timeline.py':'1ab99dea09b5d546ede8d4f450fa98d003ad91d1f72655347396b6ece3d1e2a0',
        'bundle.py':'639dc572d6593b9572d97286487f6521743ecb9bd4f8f2d41e9892e264d890db'}
for p,c in server.items():assert sha(r/p)==c
assert (r/'run01.status').read_text().strip()=='0'
assert len({v for v in (r/'run01.log').read_text().splitlines() if v.startswith('finished ')})==28
target=r/'integrity.json'
if '--create' in sys.argv:
    with target.open('x') as f:
        json.dump({p.relative_to(r).as_posix():sha(p) for p in sorted(r.rglob('*')) if p.is_file() and p!=target and p.relative_to(r).parts[0] not in ('核查','__pycache__','interim') and not p.name.endswith('.b64')},f,indent=2,ensure_ascii=True)
record=json.loads(target.read_text())
for p,h in record.items():assert sha(r/p)==h,p
print('verified',len(record),'local files, 6 server script identities, 28 completions')
