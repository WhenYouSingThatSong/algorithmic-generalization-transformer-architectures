from common86 import *
p,pr=dataset()
pr=[r for r in pr if r['kind']=='main']
assert len(pr)==938 and all(int(r['peer'])>=0 for r in pr)
# reuse identical sets of ids and interventions in each comparison
i,t=map(np.concatenate,zip(*(tuple(pairs(role,pr)) for role in ['peer','id'])))
ids=np.arange(len(i));x0=x[i];y0=y[i];p0=p[i]
def getcarry(X):
    L=[];Z=[]
    for a in range(0,len(X),32):
        b=ids[a:a+32]
        h,q=roll(model,X[b],32)
        L.append(h[np.arange(len(b)),t[b]-1])
        Z.append(q)
    return np.vstack(L),np.vstack(Z)
h,pp=getcarry(x0)
assert np.array_equal(pp,p0)
m=x0[ids,t+1];current=y0[ids,t]
x1=x0.copy()
# same input at same time gets same change
x1[ids,t+1]=1+(m-1+np.random.default_rng(8603).integers(1,10,x.shape)[i,t+1])%10
assert np.all(m!=x1[ids,t+1])
y1=trace(w,x1)
assert np.all(y1[ids,t]==current)
assert np.array_equal(current==0,y1[ids,t+1]==y0[ids,t+1])
g,new=getcarry(x1)
assert all(np.array_equal(a[:u+1],b[:u+1]) for a,b,u in zip(h,g,t))
def exchange(place):
    joint=h.copy()
    if place=='focus':joint[ids,t+1]=g[ids,t+1]
    if place=='right':joint[ids,t+2]=g[ids,t+2]
    if place=='eq':joint[:,-1]=g[:,-1]
    if place=='rest':
        joint=g.copy();joint[ids,t+1]=h[ids,t+1]
    return joint
def run():
    for name,X,K in [('original',x0,h),('reinject',x1,h),('carry',x0,exchange('focus')),('both',x1,exchange('focus')),
                     ('right',x0,exchange('right')),('eq',x0,exchange('eq')),('rest',x0,exchange('rest')),('new',x1,g)]:
        result=advance(model,X,K,3)
        if name in ['original','new']:
            assert np.array_equal(result,(p0 if name=='original' else new)[ids[:,None],t[:,None]+np.arange(3)])
        for j in ids:
            u=t[j];first=result[j,0]
            put('raw',pair=j%len(pr),i=i[j],t=u,role='peer' if j<len(pr) else 'id',mode=name,
                back=int(pr[j%len(pr)]['back']),old_m=m[j],new_m=x1[j,u+1],cur=current[j],old=y0[j,u+1],new=y1[j,u+1],
                pred=first,old1=int(first==y0[j,u+1]),new1=int(first==y1[j,u+1]),
                new3=int(np.all(result[j]==y1[j,u+1:u+4])),both_clean=int((p0[j,u]==y0[j,u+1])&(new[j,u]==y1[j,u+1])))
run()
for role in ['peer','id']:
    rows=[r for r in tables['raw'] if r['role']==role]
    for group in ['distinct','same','aligned','back','miss']:
        subset=[r for r in rows if (r['cur']==0 if group=='same' else r['cur']!=0 and (group=='distinct' or group=='aligned' and r['both_clean'] or group=='back' and r['back'] or group=='miss' and not r['back']))]
        for mode in dict.fromkeys(r['mode'] for r in rows):
            sub=[r for r in subset if r['mode']==mode]
            if not sub:continue
            base=[r for r in subset if r['mode']=='original']
            put('response',role=role,group=group,mode=mode,N=len(sub),unique=len(set((r['i'],r['t']) for r in sub)),
                old=sum(r['old1'] for r in sub),new=sum(r['new1'] for r in sub),follow3=sum(r['new3'] for r in sub),
                changed=sum(a['pred']!=b['pred'] for a,b in zip(base,sub)))
flush()
