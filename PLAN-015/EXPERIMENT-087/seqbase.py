from base import *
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

def init(tag,s,root):
    folder={'KG':'kg-r8-d8','Poly':'poly-11'}[tag]
    path=Path(f'tmp/runs/plan012-runs/c{s}/{folder}/model.pt')
    _,w,model=load(path,'cpu')
    check_world(w)
    model.eval()
    z=capture(tag,s,32,root,sha(path))
    assert np.all(w.transitions.numpy()[z['y'][:,:-1],z['x'][:,1:]-w.operator_offset]==z['y'][:,1:])
    return model,w,z
def roll(model,x,T):
    hs=[];ps=[]
    for i in range(0,len(x),32):
        a=torch.as_tensor(x[i:i+32])
        _,h=model(a,torch.full((len(a),),x.shape[1]),rounds=T,return_states=True)
        hs.append(h.transpose(0,1).numpy())
        ps.append(model.readout(h[:,:,-1]).argmax(-1).numpy().T)
    return np.concatenate(hs),np.concatenate(ps)
def trace(w,x):
    a=x.copy()
    for i in range(1,x.shape[1]):a[:,i]=w.transitions.numpy()[a[:,i-1],x[:,i]-w.operator_offset]
    return a
def transplant(h,g,idx):
    a=h.copy();a[:,idx]=g[:,idx]
    return a


def fit(X,Y,n):
    mu=X.mean(0,dtype='d');sd=X.std(0,dtype='d').clip(min=1e-5)
    Z=((X-mu)/sd).clip(-12,12)
    Q=np.eye(n)[Y];b=Q.mean(0)
    W=np.linalg.solve(Z.T@Z+len(Z)*.1*np.eye(Z.shape[1]),Z.T@(Q-b))
    return lambda x:((((x-mu)/sd).clip(-12,12)@W+b).argmax(-1))
def source(tag):
    poly=tag=='Poly';seed=19 if poly else 17
    M,w,z=init(tag,seed,A)
    wh=sha(Path('tmp/runs/plan012-runs')/('c19/poly-11' if poly else 'c17/kg-r8-d8')/'model.pt')
    assert wh==('40cbe05b3d5f4e1d16352e69d0c8b6ba8e397ef38044b5b8617927f39cc40768' if poly else '1340a57933c67100816bce91aab3c1f8570be85c50ee4f5243679eb156e99c71')
    train=capture(tag,seed,32,B,wh)
    if poly:
        f=Path('tmp/plan015-c-086/base/episodes.csv')
        assert sha(f)=='acf0232817d6a23aeb318ae8ef666d28d8d661b7d71f1f83aefc0eb6215892ee'
        dat=rows(f)
        x=np.array([list(map(int,r['tokens'].split())) for r in dat])
        p=np.array([list(map(int,r['pred'].split())) for r in dat])
        assert np.array_equal(x,np.random.default_rng(861216).integers(1,11,(2048,32),dtype=np.int32))
        H,P=roll(M,x,32)
        assert np.array_equal(p,P)
        z=dict(x=x,h=H,raw=P,y=trace(w,x))
    assert not set(map(tuple,train['x']))&set(map(tuple,z['x']))
    return M,w,z,train
