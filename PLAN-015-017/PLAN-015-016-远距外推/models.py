from bench import *
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.set_float32_matmul_precision('highest')
torch.set_grad_enabled(False)
from stage1_data import GraphInputs,collate
from frozen_long import get_model, sources, read, PLAN, REFERENCE, SEEDS, load_model
from stage1_model import LoopModel, ModelConfig
from types import SimpleNamespace
from frozen_long_trace import finite
assert sha(PLAN/'stage1_model.py')=='a569f832ff3a55c18e802ada5e45b486ce5ad62c76c41b228445eaa8754d4d2a'
args=SimpleNamespace(data=Path('tmp'),d_root=Path('tmp/plan014-s2-d01'))
arms='C D1 D2 D3 A C0 TF-C TF-A'.split()
def get(arm,seed):
    if arm in ('D2','D3'):
        prev=ROOT.parent/'plan015-expanded088-v1/natural01/full500.csv'
        assert sha(prev)=='ac13cd00eefff1ae7e6bffbb35803489fb0dca53e3e0408c4c63d1d899f17844'
        with prev.open() as f:pin={r['sha256'] for r in csv.DictReader(f) if r['arm']==arm and int(r['seed'])==seed}
        folder=args.data/'plan016-supervision113-v2/runs'/f'{arm}-short-{seed}'
        meta=read(folder/'trained.json');path=folder/'last.pt'
        digest=sha(path)
        assert {digest}==pin and meta['hashes']['last.pt']==digest
        assert (meta['arm'],meta['seed'],meta['hold'])==(arm,seed,'short')
        c=torch.load(path,map_location='cpu',weights_only=True)
        assert (c['seed'],c['epoch'],c['scheduler']['last_epoch'])==(seed,10,6250)
        m=LoopModel(ModelConfig(**c['config']))
        m.load_state_dict(c['model'],strict=True)
    elif arm=='TF-A':
        old=seed in (42,1234)
        path=args.data/('plan014-followup/tf-runs' if old else 'plan014-extra-tf')/'A-cls'/f'seed-{seed}'/'last.pt'
        root=PLAN/(f'results-followup-s1/tf-eval/A-cls-s{seed}' if old else f'results-extra-frozen-s1/tf-A-cls-s{seed}')
        digest=read(root/'done.json')['checkpoint']['sha256']
        m,_=load_model(path,'A-cls',seed,read(REFERENCE)['splits'],'cpu',epoch=10,expected_sha=digest,tf_only=True)
    else:
        code='D' if arm=='D1' else arm
        digest=sources(code,seed)[1];m=get_model(args,code,seed,'cpu')
    assert m.config.arm==('A' if arm in ('A','TF-A') else 'C0' if arm=='C0' else 'C')
    assert len(m.layers)==2 and m.uses_codebook and m.config.num_distance_classes==144
    return m.eval().requires_grad_(False),digest
def inputs(L):
    N=max(len(e.neighbors) for e in L);B=len(L);D=max(e.weights.shape[1] for e in L)
    valid=torch.zeros(B,N,dtype=torch.bool);source=valid.clone()
    nbr=torch.zeros(B,N,D,dtype=torch.long);weight=torch.zeros_like(nbr)
    for i,e in enumerate(L):
        n,k=e.weights.shape;valid[i,:n]=True;source[i,e.source]=True
        nbr[i,:n,:k]=torch.as_tensor(e.neighbors.clip(min=0));weight[i,:n,:k]=torch.as_tensor(e.weights)
    return GraphInputs(valid,source,torch.tensor([e.base for e in L],dtype=torch.float32),nbr,weight,weight>0)
def predict(M,L,T):
    x=inputs(L);lay=M._layout(x);s=M.initial_state(x);res=[]
    for _ in range(T):
        z=M._step(x,s,lay);s=z.state
        assert finite(z)
        mark=torch.where(z.reach_logit>=0,z.distance_logits.argmax(-1),-1)
        mark[x.source]=x.base.long()
        res.append(mark.numpy().astype(np.int16))
    return np.stack(res)
def gate():
    train=np.load(args.data/'plan014-stage1-wide-cache/train.npz')
    assert np.array_equal(np.unique(train['distance']),np.arange(-1,134))
    base=readset('id')[:3];x=inputs(base);x0=collate(base).inputs
    assert all(torch.equal(v,vars(x0)[k]) for k,v in vars(x).items())
    more=readset('degree10')[:3];w=inputs(more)
    assert int(w.edge_mask.sum())==sum((e.weights>0).sum() for e in more)
    assert any(int(e.parent_bits.max())>255 for e in more)
    reg={}
    for arm in arms:
        for seed in SEEDS:
            m,digest=get(arm,seed);reg[f'{arm}_{seed}']=digest
            if seed==42:
                predict(m,base,6);pred=predict(m,more,3)
                assert pred.shape[0]==3
                print(arm,'OK',flush=True)
    assert len(set(reg.values()))==len(reg)==56
    (ROOT/'verified.json').write_text(json.dumps(reg,indent=2))
if __name__=='__main__':gate()
