from common85 import *
for task,s,d in [('Poly',19,0),('KG',17,1),('KG',18,1)]:
    model,w,z=init(task,s,B)
    x,y,p,h=[z[k][:96] for k in ('x','y','raw','h')]
    xp=x.copy();xp[:,0]=(xp[:,0]+np.random.default_rng(8501).integers(1,len(w.transitions),size=len(x)))%len(w.transitions)
    if task=='Poly':
        bad=xp[:,0]==0
        print('out-of-support candidates',bad.sum(),flush=True)
        xp[bad,0]=1+(x[bad,0]-1+np.random.default_rng(8509).integers(1,10,size=bad.sum()))%10
        assert (xp>0).all() and (xp<11).all()
    yp=trace(w,xp)
    assert np.all(yp!=y)
    g,q=roll(model,xp,25)
    for r in [6,14,24]:
        a=r+d
        own=h[:,r-1];other=g[:,r-1]
        ok=(p[:,r-2:r+1]==y[:,a-1:a+2]).all(1)&(q[:,r-2:r+1]==yp[:,a-1:a+2]).all(1)
        assert np.array_equal(advance(model,x,own,1)[:,0],p[:,r])
        assert np.array_equal(advance(model,xp,other,1)[:,0],q[:,r])
        modes={str(i):i for i in range(33)}
        modes.update(past=slice(1,a),local=slice(a,a+2),future=slice(a+2,32),ops=slice(1,32),full=slice(None))
        for pos,idx in modes.items():
            t=advance(model,x,transplant(own,other,idx),1)[:,0]
            for sub,m in [('all',np.ones(len(x),bool)),('aligned',ok)]:
                put('scan',task=task,seed=s,r=r,step=a,position=pos,subset=sub,N=m.sum(),
                    changed=(m&(t!=p[:,r])).sum(),donor=(m&(t==yp[:,a+1])).sum(),
                    original=(m&(t==y[:,a+1])).sum(),as_donor=(m&(t==q[:,r])).sum())
        top=sorted([(v['donor'],v['changed'],v['position']) for v in tables['scan'][-len(modes)*2:] if v['subset']=='aligned' and v['position'].isdigit()],reverse=True)[:4]
        print(task,s,r,'aligned',ok.sum(),top,flush=True)
flush()
