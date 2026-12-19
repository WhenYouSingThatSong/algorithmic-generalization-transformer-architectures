from pathlib import Path
import pandas as pd,sys,hashlib,io,lzma,tarfile,base64
here=Path(__file__).parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pack(name,files):
    tar=io.BytesIO()
    with tarfile.open(fileobj=tar,mode='w') as t:
        for f in files:t.add(here/f,arcname=f)
    x=base64.b64encode(lzma.compress(tar.getvalue())).decode()
    with (here/(name+'.b64')).open('x') as h:
        for j in range(0,len(x),4096):h.write(x[j:j+4096]+'\n')
    print(name,len(x),sha(here/(name+'.b64')))
if __name__=='__main__':
    run=sys.argv[1]
    assert (here/run/'DONE').exists()
    F=[];folder=here/(run+'-review');folder.mkdir()
    for tag in (['probe','lens','model'] if run=='obs01' else ['probe']):
        A=[]
        for d in sorted(p for p in (here/run).iterdir() if p.is_dir()):
            arm,seed=d.name.split('-')
            for f in sorted(d.glob('*'+tag+'.csv')):
                r=pd.read_csv(f);r['seed']=seed;r['arm']=arm;r['task']=f.name.split('-')[0]
                A.append(r)
        assert len(A)==(28 if tag=='model' else 84)
        z=pd.concat(A,ignore_index=True)
        p=folder/(tag+'.csv');z.to_csv(p,index=False);F.append(str(p.relative_to(here)))
        if tag=='lens': print('mismatch',z.mismatch.sum(),'/',z.n.sum())
    if run=='obs01':
        F+=['sel01/sites.csv','sel01/counts.csv']
    pack(run,F)
