from pathlib import Path
import hashlib,sys
here=Path(__file__).parent
old=here.parent/'plan015-review088-v1'
a=(old/'replay.py').read_bytes()
b=(old/'exact.py').read_bytes()
assert hashlib.sha256(a).hexdigest()=='1ed330c760f3c70155dcb667325da53196de1f808bff44e269d2006fcf146b99'
assert hashlib.sha256(b).hexdigest()=='a060f9eab77cca503bbe88ab0711afc142811e8d43e9a461eeeef45d4c9edd00'
exec(a.decode().split('def paired(')[0])
from simulator import step
exec('def graph('+b.decode().split('def graph(')[1].split('def trace(')[0])
import pickle
SPLITS=['test_id','sparse','depth20']
ARMS=['C','TF-C','D1','D2','D3']
SEEDS=[7,42,1234,2024,2025,2026,7777]
def dump(file,rows):
    with file.open('x',newline='') as f:
        c=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        c.writeheader()
        c.writerows(rows)
def read(file):
    with file.open() as f:return list(csv.DictReader(f))
def local(g,v):
    direct={i for i,w in g.incoming[v]}
    return {v}|direct|{k for i in direct for k,w in g.incoming[i]}
