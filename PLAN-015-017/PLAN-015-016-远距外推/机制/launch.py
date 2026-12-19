import sys,os,subprocess,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
here=Path(__file__).parent
assert 1<=int(sys.argv[3])<=12
path=here/sys.argv[1];path.mkdir()
def go(w):
    a,s=w
    with (path/f'{a}-{s}.log').open('x') as log:
        q=subprocess.run([sys.executable,'-Bu',str(here/sys.argv[2]),str(path/f'{a}-{s}'),a,str(s)]+sys.argv[4:],stdout=log,stderr=subprocess.STDOUT)
    print(a,s,q.returncode,time.ctime(),flush=True)
    return q.returncode
jobs=[(a,s) for s in (7,42,1234,2024,2025,2026,7777) for a in ('C','D1','D2','D3')]
with ThreadPoolExecutor(max_workers=int(sys.argv[3])) as ex:
    codes=list(ex.map(go,jobs))
assert codes==[0]*28
(path/'DONE').write_text('28\n')
