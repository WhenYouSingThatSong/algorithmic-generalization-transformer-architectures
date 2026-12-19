from pathlib import Path
import hashlib,sys
here=Path(__file__).parent
hist=here.parent/'plan015-review088-v1'
s=(hist/'replay.py').read_bytes()
assert hashlib.sha256(s).hexdigest()=='1ed330c760f3c70155dcb667325da53196de1f808bff44e269d2006fcf146b99'
exec(s.decode().split('def paired(')[0])
arms=['C','D1','D2','D3']
seeds=[7,42,1234,2024,2025,2026,7777]
tasks=['test_id','sparse','depth20']
def pool(k):
    return [x for i,x in enumerate(graphs(args,k)) if k=='depth20' or not 96<=i<128]
def save(name,rows):
    with (out/name).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
