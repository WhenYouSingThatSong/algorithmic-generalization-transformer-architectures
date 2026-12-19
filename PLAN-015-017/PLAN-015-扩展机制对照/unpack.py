"""Import only known textual result types from the server, creating new files."""
import json,base64,gzip,hashlib,sys,re
from pathlib import Path
root=Path(__file__).parent
name=Path(sys.argv[1]);data=json.loads(gzip.decompress(base64.b64decode(name.read_bytes())))
for path,(sha,content) in data.items():
    assert re.fullmatch(r'[A-Za-z0-9_.\-/]+',path) and not path.startswith('/') and '..' not in path
    assert path.endswith(('.csv','.txt','.log','.json','.status'))
    dest=root/path
    assert dest.resolve().is_relative_to(root.resolve())
    buf=content.encode()
    assert hashlib.sha256(buf).hexdigest()==sha
    if dest.exists():assert dest.read_bytes()==buf
    else:
        dest.parent.mkdir(exist_ok=True,parents=True)
        with dest.open('xb') as f:f.write(buf)
    print(path,len(buf))
