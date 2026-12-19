"""Beyond MR, frozen C. Steps r are one-based. No progress chosen on test."""
from common85 import *
import torch
torch.set_num_threads(5)
torch.set_grad_enabled(False)
sys.path.insert(0,'PLAN-012')
from beyond_tasks.eq_eval import load
from beyond_tasks.eq_edit import check_world
calpath=B/'seq_v2/calibration.csv'
assert sha(calpath)=='7e8b859d6db76edf36c527f2c843b4dd5e28c9aecd8ac4e40c3829d890ca0d5b'
def capture(tag,s,n,base,weight):
    m,z=read(base/'seq'/f'{tag}-{s}-{n}.npz','h logits x y')
    assert m['diff']==0 and m['weight']==weight
    z['eq']=z['h'][:,:,-1]
    z['raw']=z['logits'].argmax(-1)
    return z
def advance(model,x,h,steps=2):
    if len(x)>32:
        return np.vstack([advance(model,x[i:i+32],h[i:i+32],steps) for i in range(0,len(x),32)])
    # Resume all tokens after round r, with the original input reinjected on each pass.
    X=torch.tensor(np.concatenate([x,np.full((len(x),1),model.eq)],axis=1),dtype=torch.long)
    emb=model.embedding(X)
    a=torch.as_tensor(h)
    preds=[]
    for _ in range(steps):
        a=a+emb
        for block in model.blocks:a=block(a,None)
        a=model.final_norm(a)
        preds.append(model.readout(a[:,-1]).argmax(-1).numpy())
    return np.stack(preds,1)
def run(model,world,z,r,d,m):
    # Same operators throughout. Start from the original receiver with its original input reinjected.
    x,y,p=z['x'],z['y'],z['raw']
    n=len(x[0]); a=r+d
    tr=world.transitions.numpy()
    xp=x.copy()
    xp[:,0]=(x[:,0]+np.random.default_rng(841+n).integers(1,len(tr),size=len(x)))%len(tr)
    bad=xp[:,0]==0
    print('old',n,r,bad.sum(),flush=True)
    xp[bad,0]=1+(x[bad,0]-1+np.random.default_rng(8509).integers(1,10,size=bad.sum()))%10
    assert (xp>0).all() and (xp<11).all()
    yp=xp.copy()
    for j in range(1,n):yp[:,j]=tr[yp[:,j-1],xp[:,j]-world.operator_offset]
    assert (yp!=y).all()
    hidden=[];raw=[]
    for b in range(0,len(x),32):
        _,h=model(torch.tensor(xp[b:b+32]),torch.full((32,),n),rounds=r+2,return_states=True)
        raw.append(model.readout(h[:,:,-1]).argmax(-1).numpy().T)
        hidden.append(h[r-1].numpy())
    pp=np.vstack(raw);g=np.vstack(hidden)
    own=z['h'][:,r-1]
    assert np.array_equal(advance(model,x,own),p[:,r:r+2])
    assert np.array_equal(advance(model,xp,g),pp[:,r:r+2])
    base=(p[:,r-2:r+1]==y[:,a-1:a+2]).all(1)
    good=base&(pp[:,r-2:r+1]==yp[:,a-1:a+2]).all(1)
    # 'other' includes the initial position; 'ops' only the operator positions.
    for mode,pos in [('eq',slice(-1,None)),('other',slice(None,-1)),('ops',slice(1,-1)),('full',slice(None))]:
        h=own.copy()
        h[:,pos]=g[:,pos]
        nxt=advance(model,x,h)
        for subset,mask in [('all',np.ones(len(x),bool)),('paired',good)]:
            put('prefix',**m,r=r,d=d,mode=mode,subset=subset,receiver_ok=base.sum(),N=mask.sum(),
                donor=((nxt[:,0]==yp[:,a+1])&mask).sum(),original=((nxt[:,0]==y[:,a+1])&mask).sum(),
                both=((nxt==yp[:,a+1:a+3]).all(1)&mask).sum(),
                changed=((nxt[:,0]!=p[:,r])&mask).sum(),imitate=((nxt[:,0]==pp[:,r])&mask).sum())
for c in csv.DictReader(calpath.open()):
    tag=c['task'];s=int(c['seed'])
    if tag!='Poly' or s!=19:continue
    folder={'FSC':'fsc-s16-f8-a100','KG':'kg-r8-d8','Poly':'poly-11'}[tag]
    path=Path(f'tmp/runs/plan012-runs/c{s}/{folder}/model.pt')
    _,world,model=load(path,'cpu')
    check_world(world)
    model.eval()
    for n in (15,32):
        z=capture(tag,s,n,A,sha(path))
        for r in ([6,9] if n==15 else [6,14,24]):
            run(model,world,z,r,int(c['read_offset']),dict(task=tag,seed=s,n=n))
    print(tag,s,flush=True)
flush()
