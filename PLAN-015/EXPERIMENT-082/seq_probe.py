from common import *
from eq_detail import detail
# d labels s_{r+d}. r starts at 1. Candidate value and address are calibrated independently.
def seq(tag,seed,role,n):
    base=new if role=='dev' else old
    m,z=read(base/'seq'/f'{tag}-{seed}-{n}.npz')
    assert not m['diff'] and z['h'].shape==(256,n,n+1,256)
    r=np.arange(4,n-4)
    a=z['attention'][:,r-1].reshape(256,len(r),6,-1)
    return dict(z=z,r=r,eq=z['h'][:,r-1,-1],log=z['logits'][:,r-1],peak=a.argmax(-1),
                p=z['logits'].argmax(-1),x=z['x'],y=z['y'],n=n,w=m['weight'])
def flat(h):return h.reshape(-1,h.shape[-1])
def label(q,d,key='y'):return q[key][:,q['r']+d]
def design(q,a):
    # Balanced three-slot local task. Class is relative to a candidate pointer, not actual usage.
    p=q['r'][:,None]+a+np.arange(-1,2)
    assert p.min()>=1 and p.max()<q['n']
    h=q['z']['h']
    aligned=h[:,(q['r']-1)[:,None],p]
    first=h[:,0,p]
    return flat(aligned),flat(first),np.tile(np.arange(3),256*len(p))
def chosen(q,d):
    return q['p'][:,q['r']-1]==label(q,d)
def shift_acc(d,y,p):
    return int((np.roll(y,1,axis=0)==p.reshape(y.shape)).sum())
def run(tag,seed,K):
    train={n:seq(tag,seed,'dev',n) for n in [15,32]}
    test={n:seq(tag,seed,'test',n) for n in ([15,20,32] if tag=='KG' else [15,32])}
    assert len({q['w'] for q in [*train.values(),*test.values()]})==1
    for n in train:
        assert not set(map(tuple,train[n]['x']))&set(map(tuple,test[n]['x']))
    meta=dict(task=tag,seed=seed)
    q=train[15]
    offsets=range(-2,3)
    # Independent dev split for selecting one candidate from each of three readouts.
    weights={}
    for d in offsets:
        y=label(q,d)
        scoreval=ridge(flat(q['eq'][:128]),one(y[:128].ravel(),K),flat(q['eq'][128:]))
        weights[d]=(scoreval.argmax(1)==y[128:].ravel()).mean()
    probed=max(offsets,key=weights.get)
    native=max(offsets,key=lambda j:chosen(q,j).mean())
    fit,head,lag=max(((q['peak'][:,:,h]==q['r']+d).mean(),h,d) for h in range(6) for d in offsets)
    put('calibration',**meta,read_offset=native,read_hit=chosen(q,native).mean(),linear_offset=probed,
        linear_hit=weights[probed],layer=head//2+1,head=head%2+1,addr_offset=lag,addr_hit=fit)
    for n,v in test.items():
        t=dict(**meta,n=n)
        current=label(v,probed)
        pk=v['peak'][:,:,head]
        rp=v['r']+lag
        vis=pk==rp
        H=v['z']['h']
        # Native head and independent probe are retained even when both are weak.
        for length in ([15,32] if n==32 else [15]):
            u=train[length]
            key=dict(**t,fit=length)
            trainY=np.hstack([one(label(u,d).ravel(),K) for d in offsets])
            states={}
            for feature in ['eq','log']:
                A=flat(u[feature]);B=flat(v[feature])
                pred=ridge(A,trainY,B).reshape(-1,5,K).argmax(-1)
                states[feature]=pred[:,probed+2].reshape(current.shape)
                for d in offsets:
                    yy=label(v,d); z=pred[:,d+2]
                    put('state',**key,feature=feature,d=d,N=yy.size,hit=int((z==yy.ravel()).sum()),
                        mismatched=shift_acc(d,yy,z),native=int(chosen(v,d).sum()))
            raw=v['p'][:,v['r']-1]
            # Report agreement on the reference and on the model's own top-1, including disjoint cases.
            miss=raw!=current
            learned=states['eq']
            put('disagreement',**key,offset=probed,N=miss.size,miss=miss.sum(),read_ref=((learned==current)&miss).sum(),
                read_native=((learned==raw)&miss).sum(),log_ref=((states['log']==current)&miss).sum(),
                address_on=vis.sum(),addr_on_miss=(vis&miss).sum())
            aa=design(u,lag);bb=design(v,lag)
            role=[]
            for i in (0,1):
                guess=ridge(aa[i],one(aa[2],3),bb[i]).argmax(-1)
                role.append((guess==bb[2]).sum())
            # Operation identities are distinct from cumulative state labels.
            nums=np.unique(u['x'][:,1:])
            assert np.array_equal(nums,np.unique(v['x'][:,1:]))
            opY=np.hstack([one(np.searchsorted(nums,label(u,d,'x').ravel()),len(nums)) for d in [lag,lag+1]])
            ids=ridge(flat(u['eq']),opY,flat(v['eq'])).reshape(-1,2,len(nums)).argmax(-1)
            opnow=label(v,lag,'x')
            following=label(v,lag+1,'x')
            put('position',**key,N=vis.size,peak=vis.sum(),roles=len(bb[2]),role_hit=role[0],static_hit=role[1],
                operators=len(nums),current=(nums[ids[:,0]]==opnow.ravel()).sum(),next_op=(nums[ids[:,1]]==following.ravel()).sum())
            if n==32:
                detail(tag,seed,v,u,key,head,lag,probed,K)
            if tag=='KG' and n==20:
                both=label(v,0)!=label(v,1)
                for a in (0,1):
                    m=both&(raw==label(v,a))
                    put('kg_switch',**key,match=a,N=m.sum(),peak_r=(m&(pk==v['r'])).sum(),
                        peak_plus=(m&(pk==v['r']+1)).sum(),decode_r=(m&(learned==label(v,0))).sum(),
                        decode_plus=(m&(learned==label(v,1))).sum())
        # Compare displacements of EQ with chronological trajectories. Match by actual scheduled step,
        # same reference state change flag, and continuous prior read agreement, never by future labels.
    print(tag,seed,flush=True)
for tag,K in [('KG',100),('FSC',16),('Poly',11)]:
    for seed in (17,18,19):run(tag,seed,K)
flush()
