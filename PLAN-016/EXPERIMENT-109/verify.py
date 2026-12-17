"""Read-only counter consistency and comparisons for the report."""
import csv,statistics as st,hashlib
from pathlib import Path
p=Path(__file__).with_name('counts.csv')
assert hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()=='9ceb529e1bc5752da457b0890fba94379bb7f61abe0b158cad0fe82287d7093e'
rows=list(csv.DictReader(p.open()))
rr={(x['split'],x['phase'],x['role'],x['part'],int(x['seed']),x['arm']):x for x in rows}
assert len(rr)==len(rows)==840
for (sp,t,k,g,s,a),x in rr.items():
    n=int(x['n'])
    assert int(rr[sp,t,k,g,s,'D']['n'])==n
    assert int(rr[sp,t,k,'all',s,a]['n'])>=int(rr[sp,t,k,'common',s,a]['n'])>=int(rr[sp,t,k,'stable_history',s,a]['n'])
    if k=='reject1':assert n==int(rr[sp,t,'unchanged',g,s,a]['n'])
    for mode in ('intact','self','in','both'):
        c,o,m,l,h=[int(x[mode+'_'+f]) for f in ('correct','old','missed','lost','saved')]
        assert c-int(x['intact_correct'])==h-l and 0<=c<=n-m and 0<=l<=n-c and 0<=h<=c
        if k.startswith('accept'):assert c+o+m<=n
        else:assert c==o
for sp in ('sparse','depth20'):
    for k in ('unchanged','reject1','accept1','acceptMore'):
        q=[x for (spl,t,kind,g,s,a),x in rr.items() if spl==sp and t=='advance' and kind==k and g=='common']
        print(sp,k)
        for a in 'CD':
            sub=[x for x in q if x['arm']==a]
            assert len(sub)==7
            correct=[100*int(x['intact_correct'])/int(x['n']) for x in sub]
            print(a,'n/errors/old',sum(int(x['n']) for x in sub),sum(int(x['n'])-int(x['intact_correct']) for x in sub),sum(int(x['intact_old']) for x in sub),'avg',format(st.mean(correct),'.2f'))
            if a=='D' and k in ('reject1','accept1'):
                print('self impact more negative',sum(int(x['self_correct'])<int(x['in_correct']) for x in sub),'less negative',sum(int(x['self_correct'])>int(x['in_correct']) for x in sub))
print('PASS')
