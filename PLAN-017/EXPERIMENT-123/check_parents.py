"""Read only the 123 trace archive. Print parent checks for each arm."""
import json, gzip, hashlib, csv, sys
from pathlib import Path

root = Path(sys.argv[1])
meta = json.loads((root/'run.json').read_text())
writer = csv.writer(sys.stdout, lineterminator='\n')
writer.writerow(['arm','T','n','miss','blank','parent_valid','matches_sum','miss_parent_valid','miss_matches_sum','late','late_blank','first_hit_lost'])
for arm,h in meta['traces'].items():
    src = root/(arm+'.jsonl.gz')
    if hashlib.sha256(src.read_bytes()).hexdigest() != h:
        raise ValueError(src)
    counts = {t:[0]*10 for t in (10,18,34,62)}
    with gzip.open(src,'rt') as f:
        for line in f:
            r=json.loads(line)
            T,w=r['T'],r['wait']
            if not w:
                continue
            v,y=r['value'],r['truth'][126]
            s=T-1-w
            a,b=(v[s-2][i] for i in r['parents'][126])
            got=v[s-1][126]
            valid=max(a,b)<23
            match=valid and got==(a+b)%23
            late=got!=y and v[-2][126]==y
            lost=any(row[126]==y for row in v[s-1:-1]) and v[-2][126]!=y
            for j,event in enumerate([1,got!=y,got>=23,valid,match,got!=y and valid,
                                      got!=y and match,late,late and got>=23,lost]):
                counts[T][j]+=int(event)
    for T,row in counts.items():
        assert row[0]==256
        writer.writerow([arm,T,*row])
