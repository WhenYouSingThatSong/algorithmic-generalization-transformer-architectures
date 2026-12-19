"""Verify the transferred report against captures and archived counts, no accelerator or model."""
import csv,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
def read(name):
    with (root/'tables'/(name+'.csv')).open(encoding='utf-8') as f:return list(csv.DictReader(f))
def check():
    count=0
    for line in (root/'checksums.txt').read_text().splitlines():
        name,n,sha=line.split()
        if name in ('seq_seq_cases.csv','graph_return_rows.csv'):continue
        assert hashlib.sha256((root/'tables'/name).read_bytes()).hexdigest()==sha
        assert len(read(name[:-4]))==int(n)
        count+=1
    with (root.parent/'EXPERIMENT-081/tables/files.csv').open() as f:old={r['file']:r for r in csv.DictReader(f)}
    a=read('seq_sources')+read('graph_sources')
    assert len(a)==39+124 and len({r['path'] for r in a})==len(a)
    for row in a:
        name=Path(row['path']).name
        if 'obs-c-v1/' in row['path']:assert row['sha']==old[name]['binary']
        if '/seq/' in row['path']:assert row['diff']=='0'
    assert len({r['identity'] for r in a})==18
    for row in read('seq_position'):
        assert int(row['N'])==256*(int(row['n'])-8)
        assert int(row['roles'])==3*int(row['N'])
    for r in read('seq_calibration'):
        sub=[z for z in read('seq_state') if (z['seed'],z['task'],z['n'],z['feature'])==(r['seed'],r['task'],'32','eq')]
        assert len(sub)==10
    for r in read('seq_seq_errors'):
        if r['kind']=='previous' and r['task']=='KG' and r['seed']=='18':
            assert (int(r['N']),int(r['back']))==(131,127)
    for fit in ['15','32']:
        z=[r for r in read('seq_seq_errors') if r['task']=='Poly' and r['seed']=='19' and r['fit']==fit]
        assert sum(int(r['N']) for r in z)==120 and sum(int(r['back']) for r in z)==84
    forecast=read('graph_forecast')
    assert len(forecast)==16*5*6
    for group in {(r['split'],r['seed'],r['event']) for r in forecast}:
        q=[r for r in forecast if (r['split'],r['seed'],r['event'])==group]
        assert len({r['features'] for r in q})==6
        assert len({(r['train'],r['train_pos'],r['test'],r['positive']) for r in q})==1
        for r in q:
            if r['auc']:
                assert 0<=float(r['auc'])<=1 and 0<=float(r['ap'])<=1
            else:
                assert any(int(r[x]) in (0,int(r[y])) for x,y in [('positive','test'),('train_pos','train')])
    first=read('first')
    assert len(first)==48
    for r in first:
        t=[q for q in forecast if all(q[k]==r[k] for k in ('split','seed','event','features'))]
        assert len(t)==1 and all(t[0][k]==r[k] for k in ('test','positive','positive_graphs'))
        assert r['auc'] and int(r['train_pos'])>=int(t[0]['train_pos'])
    for r in read('matched'):
        t=next(q for q in read('graph_onset') if q['relative']=='-1' and all(q[k]==r[k] for k in ('split','seed')))
        assert int(r['N'])==(int(t['parent_bad']) if r['bad_parent']=='1' else int(t['N'])-int(t['parent_bad']))
        assert 0<=int(r['larger'])<=int(r['paired'])<=int(r['N'])
    for r in read('joint'):
        z=[q for q in read('seq_state') if q['feature']=='eq' and q['fit']=='15' and q['n']=='32' and all(q[k]==r[k] for k in ('seed','task'))]
        for i,key in enumerate(['h_left','h_right']):
            t=next(q for q in z if int(q['d'])==int(r['left'])+i)
            assert 0<=int(t['hit'])-int(r[key])<=int(t['N'])-int(r['N'])
            assert int(r['h_both'])<=int(r[key])<=int(r['N'])
    assert sum(int(r['N']) for r in read('paired'))==352
    print('PASS',count,'CSV tables,',len(a),'inputs, 18 C weights, task counts and probe denominators.')
if __name__=='__main__':check()
