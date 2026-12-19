"""Read-only export of per-seed scores, pair results and per-event interventions."""
from pathlib import Path
import pandas as pd,numpy as np,sys,hashlib,base64,lzma,tarfile,io
here=Path(__file__).parent
folder=here/sys.argv[1]
def dump(name,z):
    z.to_csv(folder/(name+'.csv'),index=False,float_format='%.9g')
def pack(name,files):
    b=io.BytesIO()
    with tarfile.open(fileobj=b,mode="w") as a:
        for f in files:a.add(here/f,arcname=f)
    x=base64.b64encode(lzma.compress(b.getvalue())).decode()
    with (here/(name+'.b64')).open('x') as f:
        for i in range(0,len(x),4096):f.write(x[i:i+4096]+'\n')
    print(name,len(x),hashlib.sha256((here/(name+'.b64')).read_bytes()).hexdigest())
def gather(base,tag):
    d=[]
    for f in sorted((here/base).glob('*/'+tag)):
        a,sd=f.parent.name.split('-')
        df=pd.read_csv(f)
        if 'arm' in df:assert df.arm.eq(a).all()
        if 'seed' in df:assert df.seed.eq(int(sd)).all()
        df['arm']=a;df['seed']=int(sd)
        d.append(df)
    return pd.concat(d,ignore_index=True)
if sys.argv[2]=='obs':
    folder.mkdir()
    assert (here/'obs01/DONE').exists()
    ap=gather('obs01','ap.csv');assert len(ap)==28*144
    dump('ap',ap)
    w=gather('obs01','model.csv');assert len(w)==28 and w.sha.nunique()==28
    dump('weights',w)
    pairs=gather('obs01','pair.csv')
    assert len(pairs)==28*2*pd.read_csv(here/'pre01/pool.csv').paired.sum()
    dump('pair',pairs)
    pack('obs',['pre01/pool.csv','pre01/pin.json','sel01/sites.csv','sel01/counts.csv']+[folder.name+'/'+f+'.csv' for f in ['weights','ap','pair']])
else:
    assert (here/'run01/DONE').exists()
    s=pd.read_csv(here/'sel01/sites.csv')
    b=gather('run01','*-before.csv.gz')
    w=gather('run01','*-history.csv.gz')
    z=gather('run01','*-changes.csv.gz')
    assert len(b[b.pos==0])==2*len(s)
    w=w.merge(s[['sid','t']].rename(columns={'t':'ix'}),on='sid',validate='many_to_one')
    q=w[w.t<=w.ix+1].groupby(['sid','arm']).bad.max().rename('mismatch').reset_index()
    q['aligned']=q.groupby('sid').mismatch.transform('max')==0
    b=b.merge(q,on=['sid','arm'],validate='many_to_one')
    assert not b.duplicated(['sid','arm','pos']).any()
    dump('before',b)
    assert not z.duplicated(['sid','arm','pos','mode','d']).any()
    assert (z.groupby(['sid','arm','pos','mode']).size()==3).all()
    cols=['sid','arm','pos','mode','d','y','fr','pred','p','edges','bad','new','fixed']
    dump('changes',z[cols])
    print('selected',len(s),'aligned',q.aligned.sum()//2,'records',len(z))
    pack('before',[folder.name+'/before.csv'])
    pack('changes',[folder.name+'/changes.csv'])
