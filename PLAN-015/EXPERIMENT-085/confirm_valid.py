from common85 import *
# Original input reinjected after every exchange. Calibrated step a differs between tasks.
for task,s,d in [('Poly',19,0),('KG',17,1),('KG',18,1)]:
    model,w,z=init(task,s,A)
    x,y,p,h=[z[k] for k in ('x','y','raw','h')]
    xp=x.copy();xp[:,0]=(x[:,0]+np.random.default_rng(873).integers(1,len(w.transitions),size=len(x)))%len(w.transitions)
    if task=='Poly':
        bad=xp[:,0]==0
        print('out-of-support candidates',bad.sum(),flush=True)
        xp[bad,0]=1+(x[bad,0]-1+np.random.default_rng(8509).integers(1,10,size=bad.sum()))%10
        assert (xp>0).all() and (xp<11).all()
    yp=trace(w,xp)
    g,q=roll(model,xp,26)
    assert (y!=yp).all()
    for r in [6,14,24]:
        a=r+d; pos=r+1
        own=h[:,r-1];other=g[:,r-1]
        ok=(p[:,r-2:r+1]==y[:,a-1:a+2]).all(1)&(q[:,r-2:r+1]==yp[:,a-1:a+2]).all(1)
        modes={'self':[],'early':[2],'left':[r],'focus':[pos],'right':[pos+1],'eq':[32],
               'focus_eq':[pos,32],'ops':list(range(1,32)),'except_focus':[j for j in range(1,32) if j!=pos],'full':list(range(33))}
        assert np.array_equal(advance(model,xp,other),q[:,r:r+2])
        for name,ids in modes.items():
            pr=advance(model,x,transplant(own,other,ids))
            if name=='self':assert np.array_equal(pr,p[:,r:r+2])
            for label,u in [('aligned',ok),('all',np.ones(len(x),bool))]:
                put('positions',task=task,seed=s,r=r,mode=name,subset=label,N=u.sum(),
                  orig=(u&(pr[:,0]==y[:,a+1])).sum(),change=(u&(pr[:,0]!=p[:,r])).sum(),
                  donor=(u&(pr[:,0]==yp[:,a+1])).sum(),second=(u&(pr[:,1]==yp[:,a+2])).sum(),
                  both=(u&(pr==yp[:,a+1:a+3]).all(1)).sum())
        if task!='Poly': continue
        # Full factorial crossing of first operand A and next multiplier B. Hold all other tokens.
        assert np.array_equal(y[:,1:],(y[:,:-1]*x[:,1:]+1)%11)
        # choose a multiplier other than the recipient's; no selection on model response
        xd=xp.copy()
        xd[:,pos]=1+(x[:,pos]-1+np.random.default_rng(855+r).integers(1,10,size=len(x)))%10
        yd=trace(w,xd)
        xb=x.copy();xb[:,pos]=xd[:,pos];yb=trace(w,xb)
        hd,pd=roll(model,xd,r+1);hb,pb=roll(model,xb,r+1)
        assert np.array_equal(hd[:,r-1,:pos],g[:,r-1,:pos])
        assert np.array_equal(hb[:,r-1,:pos],h[:,r-1,:pos])
        # AA, BA, AB, BB refer to original, new prefix only, new multiplier only, both.
        vals=np.stack([t[:,pos] for t in [y,yp,yb,yd]],axis=1)
        distinct=(np.diff(np.sort(vals,axis=1),axis=1)>0).all(1)
        good=distinct&ok&(pd[:,r-2:r+1]==yd[:,a-1:a+2]).all(1)&(pb[:,r-2:r+1]==yb[:,a-1:a+2]).all(1)
        for role,src in [('initial',other),('multiplier',hb[:,r-1]),('both',hd[:,r-1])]:
            for place,j in [('focus',pos),('eq',32),('left',pos-1)]:
                pred=advance(model,x,transplant(own,src,j),1)[:,0]
                for label,u in [('distinct',distinct),('aligned',good)]:
                    c=(u[:,None]&(pred[:,None]==vals)).sum(0)
                    put('factorial',r=r,role=role,place=place,subset=label,N=u.sum(),AA=c[0],BA=c[1],AB=c[2],BB=c[3],other=u.sum()-c.sum())
        # same step value donor from a different test question, same multiplier
        clean=(p[:,r-2:r+1]==y[:,r-1:r+2]).all(1)
        ids=np.arange(len(x));js=ids.copy()
        for i in np.where(clean)[0]:
            matches=np.where(clean&(ids!=i)&(y[:,r]==y[i,r])&(x[:,pos]==x[i,pos]))[0]
            if len(matches):js[i]=matches[0]
        for j in [pos,32,pos-1]:
            pr=advance(model,x,transplant(own,own[js],j),1)[:,0]
            put('same',r=r,position=j,N=(js!=ids).sum(),hit=((js!=ids)&(pr==y[:,pos])).sum())
    print(task,s,flush=True)
flush()
