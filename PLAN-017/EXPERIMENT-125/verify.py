"""Small archive cross-check. Standard library, no torch."""
from pathlib import Path
import csv,hashlib,json
from tasks import Data,cells
HERE=Path(__file__).resolve().parent


def verify(task):
    meta=json.loads((HERE/task/'run.json').read_text())
    assert meta['seed']==17 and meta['task']==task
    reg=task=='reg'
    assert meta['steps']==(2000 if reg else 1000)
    for name in ('online.py','tasks.py','scores.csv'):
        file=HERE/task/name if name.endswith('.csv') else HERE/name
        assert hashlib.sha256(file.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==meta['files'][name]
    data=Data(task)
    lens=[4,5,6,7,8] if reg else [16,32]
    for l,n in zip(lens,[1648,1632,1632,1632,1648] if reg else [4096]*2):
        data.group('train',n,l)
    with (HERE/task/'scores.csv').open() as src:
        scores=list(csv.DictReader(src))
    assert len(scores)==len(lens)+len(list(cells(task)))
    for j,row in enumerate(scores):
        kind=row.pop('split')
        style=row.pop('style')
        s={k:int(v) for k,v in row.items()}
        n=s['pairs']
        assert s['examples']==2*n and s['pair']<=min(s['keep'],s['update'])<=n
        assert s['keep']+s['update']-s['pair']<=n
        if kind=='val':
            assert n==512//len(lens)+int(j<512%len(lens))
            group=data.group('val',n,s['length'])
        else:
            assert kind=='test' and n==256
            cell=(s['length'],s['w'],s['k'],style)
            assert cell==list(cells(task))[j-len(lens)]
            group=data.group('test',n,*cell)
        if reg:
            assert sum(r['chain'] for r in group)==s['depth']
            assert s['early']-s['lost']+s['late']==s['pre']
            assert s['pre']-s['pre_ok_final_wrong']+s['pre_bad_final_ok']==s['keep']+s['update']
            assert s['initial_guess_ok']==0 and s['initial_a_ok']==n
            assert s['slots_ok']<=8*n and s['all_ok']<=s['keep']+s['update']
        else:
            assert sum(r['x'].count(4) for r in group)==s['queries']>=s['query_ok']
            assert s['all_ok']<=s['last_ok']<=2*n
    assert meta['checks']==data.checks and meta['rejects']==data.rejects
    print('PASS',task,len(data.seen),'inputs',len(scores),'rows')


if __name__=='__main__':
    assert __debug__
    for task in ('bit','reg'): verify(task)
