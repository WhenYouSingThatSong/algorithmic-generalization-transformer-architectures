import tarfile,io,lzma,base64,sys,hashlib
from pathlib import Path
p=Path(sys.argv[1]+'.b64')
data=p.read_text().strip()+'\n'
assert hashlib.sha256(data.encode()).hexdigest()==sys.argv[2]
with tarfile.open(fileobj=io.BytesIO(lzma.decompress(base64.b64decode(data)))) as t:
    for f in t:
        p=Path(f.name)
        assert len(p.parts)==2 and p.parts[0] in ('pre01','sel01','tables01','tables02','tables03') and f.isfile() and p.suffix in ('.csv','.json','.gz')
        p.parent.mkdir(exist_ok=True)
        with p.open('xb') as h:h.write(t.extractfile(f).read())
        print(p,p.stat().st_size)
