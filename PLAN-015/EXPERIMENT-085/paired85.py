from common85 import *
f=D/'address/case.csv'
assert sha(f)=='ee0ad7089be66e9e78e704d711c17a5adb8024994b2146c000f33d691ac66f98'
rows=list(csv.DictReader(f.open()))
for ds,n in [('old',120),('fresh',248)]:
    def group(shift, mode):
        s=[r for r in rows if r['data']==ds and r['shift']==str(shift) and r['mode']==mode and r['kind']!='normal']
        a={(r['i'],r['t']):r for r in s}
        assert len(a)==len(s)==n
        return a
    base=group(0,'baseline')
    assert all(int(v['hit'])==0 for v in base.values())
    assert all(base[k]['after']==r['hit'] for k,r in group(1,'baseline').items())
    for mode in ['baseline','exchange','force','prev','next']:
        curr=group(0,mode)
        assert curr.keys()==base.keys()
        for fixed in [0,1]:
            a=[(int(base[k]['after']),int(r['after'])) for k,r in curr.items() if int(r['hit'])==fixed]
            put('paired',data=ds,mode=mode,fixed=fixed,N=len(a),both=a.count((1,1)),lost=a.count((1,0)),gained=a.count((0,1)),neither=a.count((0,0)))
flush()
