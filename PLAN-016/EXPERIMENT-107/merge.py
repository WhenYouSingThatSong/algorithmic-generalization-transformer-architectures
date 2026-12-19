from pathlib import Path
import csv,json,hashlib,gzip,base64,sys
from collections import Counter
p=Path(__file__).resolve().parent
for name in sys.argv[1:]:
    files=sorted(p.glob(name+"-*.csv"))
    assert len(files)==(42 if name=="bias" else 14),(name,len(files))
    combined=[]
    for f in files:
        with f.open() as g: rows=list(csv.DictReader(g))
        assert rows
        combined.extend(rows)
    dst=p/(name+".csv")
    with dst.open("x",newline="") as g:
        w=csv.DictWriter(g,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(combined)
    data=dst.read_bytes()
    print(name,len(combined),len(data),hashlib.sha256(data).hexdigest(),len(base64.b64encode(gzip.compress(data))))
