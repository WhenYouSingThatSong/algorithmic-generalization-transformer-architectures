from common86 import *
def feats(X):
    # Each row of the stack is a round. Select the reference operation before computing any metrics.
    stack=defaultdict(list)
    hs=[]
    def pick(key,mode=None):
        def hook(m,inp,out):
            r=min(31,1+len(stack[key]))
            if mode=='attn':
                q,k,v=out.reshape(len(out),33,3,2,128).permute(2,0,3,1,4)
                a=(q[:,1,-1:]@k[:,1].transpose(1,2)/128**.5).softmax(-1).squeeze(1)
                stack[key].append(torch.stack([a[:,r],a.argmax(-1),a.max(-1).values],-1))
                stack['value'].append(v[:,1,r])
            else:stack[key].append((inp[0] if mode=='pre' else out)[:,r].clone())
        return hook
    for j,block in enumerate(model.blocks):
        hs.append(block.register_forward_hook(pick('block'+str(j+1))))
        if j==0:hs.append(block.register_forward_hook(pick('input','pre')))
        if j==2:hs.append(block.qkv.register_forward_hook(pick('route','attn')))
    try:H,P=roll(model,X,32)
    finally:
        for h in hs:h.remove()
    F={k:torch.stack(v,1).numpy() for k,v in stack.items()}
    r=np.arange(2,32)
    F['carry']=np.zeros_like(F['input'])
    F['carry'][:,r-1]=H[:,r-2,r]
    assert np.allclose(F['input'][:,r-1],F['carry'][:,r-1]+model.embedding(torch.tensor(X[:,r])).numpy())
    return H,P,F
def collect(X):
    U=defaultdict(list);pred=[]
    for start in range(0,len(X),32):
        H,p,f=feats(X[start:start+32])
        pred.append(p)
        for k,a in f.items():U[k].append(a)
    return np.vstack(pred),{k:np.vstack(a) for k,a in U.items()}
def fit(X,Y):
    mu=X.mean(0,dtype='d');sd=X.std(0,dtype='d').clip(min=1e-5)
    Q=((X-mu)/sd).clip(-12,12)
    b=Y.mean(0);w=np.linalg.solve(Q.T@Q+.1*len(X)*np.eye(X.shape[1]),Q.T@(Y-b))
    return lambda x:((((x-mu)/sd).clip(-12,12)@w+b).reshape(len(x),3,11)).argmax(-1)
pt,F=collect(dev['x'])
assert np.array_equal(pt,dev['raw'][:,:32])
p,G=collect(x)
route=G.pop('route')
# Read previous value, current operator, current result without mixing tasks.
r=np.arange(5,29)
Y=np.hstack([np.eye(11)[v[:,r+d].ravel()] for v,d in [(dev['y'],-1),(dev['x'],0),(dev['y'],0)]])
ok={}
for k,a in G.items():
    probe=fit(F[k][:,r-1].reshape(-1,a.shape[-1]),Y)
    pr=probe(a.reshape(-1,a.shape[-1])).reshape(len(x),32,3)
    ok[k]=(pr[:,:31]==np.stack([y[:,:-1],x[:,1:],y[:,1:]],-1))
hit=p==target[:,1:]
first=np.where(~hit[:,:31],np.arange(1,32),32).min(1)
rng=np.random.default_rng(8602)
for i,t in enumerate(first):
    prev=t<32 and p[i,t-1]==y[i,t-1]
    nex=t<31 and p[i,t-1]==y[i,t+1]
    group=('clean' if t==32 else 'early' if t<4 else 'late' if t>28 else
           'both' if prev and nex else 'prev' if prev else 'next' if nex else 'main')
    put('episodes',id=i,t=t,kind=group,tokens=' '.join(map(str,x[i])),truth=' '.join(map(str,target[i,1:])),pred=' '.join(map(str,p[i])),terminal=int(hit[i,31]))
    if group in ['main','prev','next','both']:
        c=np.flatnonzero((first>t)&(x[:,t]==x[i,t])&((y[:,t-1]!=y[:,t])==(y[i,t-1]!=y[i,t])))
        # matching excludes later outcomes; nearer current value preferred if present.
        same=c[y[c,t]==y[i,t]]
        peer=rng.choice(same if len(same) else c) if len(c) else -1
        put('pairs',id=i,t=t,kind=group,peer=peer,pool=len(c),same=len(same),back=int(hit[i,t]),run3=int(hit[i,t:t+3].all()),end=int(hit[i,31]))
for k in ['main','prev','next','both','early','late','clean']:
    a=np.array([v['id'] for v in tables['episodes'] if v['kind']==k],dtype=int)
    print(k,len(a),hit[a,-1].sum(),flush=True)
for k in ['main','prev','next','both']:
    sub=[v for v in tables['pairs'] if v['kind']==k]
    for lo,hi in [(4,28),(4,19),(20,24),(25,28)]:
        for role in ['id','peer']:
            q=[v for v in sub if lo<=v['t']<=hi and v[role]>=0]
            if not q:continue
            i,t=pairs(role,q);b=hit[i,t];g=hit[i,t+1];j=hit[i,t+2];end=hit[i,31]
            again=np.array([not hit[m,u:31].all() for m,u in zip(i,t)])
            put('duration',kind=k,lo=lo,hi=hi,role=role,N=len(q),unique=len(set(i)),back=b.sum(),two=(b&g).sum(),three=(b&g&j).sum(),relapse=(b&again).sum(),
                final=end.sum(),back_final=(b&end).sum(),three_final=(b&g&j&end).sum(),at31=hit[i,30].sum(),flip32=(hit[i,30]!=end).sum())
    if k!='main':continue
    for group in ['all','back','miss','three','brief']:
        q=[v for v in sub if {'all':1,'back':v['back'],'miss':not v['back'],'three':v['run3'],'brief':v['back'] and not v['run3']}[group]]
        for role in ['id','peer']:
            if not q or not any(z[role]>=0 for z in q):continue
            i,t=pairs(role,q)
            for off in range(-2,4):
                a=t+off-1
                mass,peak,top=route[i,a].T
                put('route',group=group,role=role,offset=off,N=len(i),hit=hit[i,a].sum(),on=(peak==a+1).sum(),left=(peak<a+1).sum(),right=(peak>a+1).sum(),mass=med(mass),top=med(top))
                for key,v in ok.items():
                    before,mult,ans=v[i,a].sum(0)
                    put('layers',group=group,role=role,offset=off,key=key,N=len(i),before=before,mult=mult,ans=ans)
            for idx,m,u in zip(range(len(i)),i,t):
                if group!='all':continue
                for off in range(-2,4):
                    a=u+off-1
                    put('detail',id=m,role=role,t=u,offset=off,hit=int(hit[m,a]),peak=int(route[m,a,1]),mass=route[m,a,0],carry=int(ok['carry'][m,a,0]),value=int(ok['value'][m,a,2]))
flush()
