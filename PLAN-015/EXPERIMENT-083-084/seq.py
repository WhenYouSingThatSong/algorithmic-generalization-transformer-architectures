"""Beyond MR, frozen C. Steps r are one-based. No progress chosen on test."""
from shared import *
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
def target(z,rr,d):return z['y'][:,rr+d].ravel()
def flat(z,feat,r):return z[feat][:,r-1].reshape(256*len(r),-1)
def transfer(u,v,w,d,k,meta):
    # Equal 3-round fit blocks. Same-round long dev refit is a separate reference.
    for l in ([4,8] if w is None else [4,8,14,24]):
        test=np.arange(l,l+3)
        for train,lo,role in [(u,4,'short_early'),(u,8,'short_late')]+([] if w is None else [(w,l,'long_local')]):
            tr=np.arange(lo,lo+3)
            labels=np.hstack([np.eye(k)[target(train,tr,j)] for j in range(-2,3)])
            for f in ('eq','logits'):
                pred=fit(flat(train,f,tr),labels)(flat(v,f,test)).reshape(-1,5,k).argmax(-1)
                for j in range(-2,3):
                    y=target(v,test,j)
                    p=pred[:,j+2]
                    raw=v['raw'][:,test-1].ravel()
                    put('transfer',**meta,start=l,fit=role,feature=f,d=j,calibrated=int(d==j),N=len(y),
                        hit=(y==p).sum(),native=(raw==y).sum(),other_question=(np.roll(y,3)==p).sum())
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
def paired(model,world,z,r,d,m):
    x,y,p=z['x'],z['y'],z['raw']
    k=r+d
    offset=world.operator_offset
    tr=world.transitions.numpy()
    assert 1<=k and k+2<x.shape[1]
    op=x[:,k+1]-offset
    cur=y[:,k]
    nxt=y[:,k+1]
    assert np.array_equal(nxt,tr[cur,op])
    h=z['h'][:,r-1]
    # Full-state replay and self replacement must reproduce the recorded native trajectory.
    baseline=advance(model,x,h)
    ident=h.copy();ident[:,-1]=h[:,-1]
    assert np.array_equal(baseline,advance(model,x,ident))
    assert np.array_equal(baseline,p[:,r:r+2]),(m,r,(baseline!=p[:,r:r+2]).sum())
    prev=(p[:,r-2]==y[:,k-1])
    good=prev&(p[:,r-1]==cur)&(p[:,r]==nxt)
    cand=np.where(good)[0]
    # All contrasts share the same reference definition. Report eligibility and overlap explicitly.
    rng=np.random.default_rng(83000+r)
    avail={}
    for i in cand:
        opts=cand[cand!=i]
        rng.shuffle(opts)
        same=cur[opts]==cur[i]
        different_step=op[opts]!=op[i]
        distinct=tr[cur[opts],op[i]]!=nxt[opts]
        rules={'equal':same&different_step&distinct,'transfer':~same&different_step&distinct&(nxt[opts]!=nxt[i]),
               'shared_op':~same&~different_step}
        avail[i]={key:int(opts[val][0]) for key,val in rules.items() if val.any()}
    for control in ('equal','transfer','shared_op'):
        ids=np.array([i for i in cand if control in avail[i]],int)
        js=np.array([avail[i][control] for i in ids],int)
        take=np.array([('equal' in avail[i] and 'transfer' in avail[i]) for i in ids],bool)
        first=tr[cur[js],op[ids]]
        second=tr[first,x[ids,k+2]-offset]
        if len(ids):
            changed=h.copy()
            changed[ids,-1]=h[js,-1]
            pr=advance(model,x,changed)[ids]
            for a,(i,j) in enumerate(zip(ids,js)):
                put('pairs',**m,r=r,d=d,mode=control,receiver=i,donor=j,both=int(take[a]),
                    current=cur[i],source=cur[j],native_next=nxt[i],source_next=nxt[j],wanted=first[a],
                    read=pr[a,0],wanted2=second[a],read2=pr[a,1])
        else:pr=np.empty((0,2))
        for group,keep in [('all',np.ones(len(ids),bool)),('overlap',take)]:
            put('swap',**m,r=r,d=d,mode=control,subset=group,total=256,eligible=len(cand),N=keep.sum(),
                sources=len(set(js[keep])),follow=((pr[:,0]==first)&keep).sum(),receiver=((pr[:,0]==nxt[ids])&keep).sum(),
                donor_next=((pr[:,0]==nxt[js])&keep).sum(),both_steps=((pr[:,0]==first)&(pr[:,1]==second)&keep).sum(),
                replay_mismatch=(baseline!=p[:,r:r+2]).sum())
for c in csv.DictReader(calpath.open()):
    tag=c['task'];s=int(c['seed'])
    folder={'FSC':'fsc-s16-f8-a100','KG':'kg-r8-d8','Poly':'poly-11'}[tag]
    path=Path(f'tmp/runs/plan012-runs/c{s}/{folder}/model.pt')
    ck=sha(path)
    _,world,model=load(path,'cpu')
    check_world(world)
    model.eval()
    assert model.mode=='mr'
    u=capture(tag,s,15,B,ck)
    w=capture(tag,s,32,B,ck)
    for n in (15,32):
        v=capture(tag,s,n,A,ck)
        assert not set(map(tuple,v['x']))&set(map(tuple,(u if n==15 else w)['x']))
        m=dict(task=tag,seed=s,n=n)
        transfer(u,v,w if n==32 else None,int(c['linear_offset']),len(world.transitions),m)
        for r in ([6,9] if n==15 else [6,14,24]):
            paired(model,world,v,r,int(c['read_offset']),m)
    print(tag,s,flush=True)
flush()
