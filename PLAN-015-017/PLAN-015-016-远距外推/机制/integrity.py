from pathlib import Path
import sys,json,hashlib
root=Path(__file__).parent
target=root/'integrity.json'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if '--create' in sys.argv:
    with target.open('x') as f:
        json.dump({p.relative_to(root).as_posix():digest(p) for p in sorted(root.rglob('*')) if p.is_file() and p!=target and p.suffix not in ('.b64','.pyc') and p.relative_to(root).parts[0]!='核查'},f,indent=2)
z=json.loads(target.read_text())
for item,sha in z.items():assert digest(root/item)==sha,item
print('verified',len(z),'local files')
