"""Post-hoc stratification of existing FR outputs. No model calls."""
from pathlib import Path
import csv,numpy as np,sys
d=Path(__file__).parent/'natural01'
out=Path(sys.argv[1]);out.mkdir()
def save(name,rows):
    with (out/(name+'.csv')).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def n(x):return int(x.sum())
def first(m):return np.where(m.any(0),m.argmax(0)+1,0)
def at(x,t):return x[t-1,np.arange(len(t))]
res=[];trace=[];cross=[];times=[];graph=[];reach_back=[]
for f in sorted(d.glob('*.npz')):
    task,sd=f.stem.split('-')
    with np.load(f) as b:m={k:b[k] for k in b.files}
    Y=m['reference'];y=Y[1:];H=m['H'];T=np.arange(1,len(Y))[:,None]
    valid=m['eligible'];end=m['anchor'];mask=(T<=H)&valid
    reach=first(y>=0)
    assert (reach>0).all() and (end>=reach).all()
    ids,gs=np.unique(m['gid'],return_inverse=True)
    base=dict(task=task,seed=sd)
    good={};anchors={};early={}
    for arm in ('C','D1','D2','D3'):
        a=m[arm];right=a==y;bad=mask&~right
        at_H=at(right,H)&valid;at_r=at(right,reach)&valid;at_e=at(right,end)&valid
        good[arm]=at_H;anchors[arm]=at_e
        q=dict(**base,arm=arm)
        for label,t in [('first',first(bad)),('reach',reach),('finalized',end),('H',H)]:
            use=(t>0)&valid
            p=at(a,t);r=at(y,t);err=use&(p!=r)
            miss=err&(p<0);ghost=err&(r<0)
            hi=err&(r>=0)&(p>r);low=err&(p>=0)&(p<y[-1]);ahead=err&(p>=y[-1])&(p<r)
            assert n(err)==sum(map(n,(miss,ghost,hi,low,ahead)))
            future=((T>t)&mask&(p==y)).any(0)&err
            next_val=err&(t<H)&(p==at(y,np.minimum(t+1,H)))
            same=err&(p==y[-1])
            if label=='first':early[arm]=next_val
            if label=='reach':
                tr=first(mask&(T>reach)&right)
                moved=at(Y[:-1]!=y,tr)
                frozen=at(np.vstack([Y[0],a[:-1]])==a,tr)
                for cat,w in [('miss',miss),('high',hi),('low',low),('ahead_final',ahead&same),('ahead_other',ahead&~same)]:
                    g=w&(tr>0)
                    reach_back.append(dict(**q,category=cat,n=n(w),back=n(g),truth_unchanged_from_reach=n(g&(r==at(y,tr))),
                        back_same_truth=n(g&~moved),only_truth_changed=n(g&moved&frozen),both_changed=n(g&moved&~frozen),
                        back_before_final=n(g&(tr<end)),relapse=n(g&(bad&(T>tr)).any(0)),end_right=n(w&at_H)))
            res.append(dict(**q,point=label,n=n(use),wrong=n(err),miss=n(miss),ghost=n(ghost),
                high=n(hi),infeasible_low=n(low),feasible_ahead=n(ahead),future=n(future),next_val=n(next_val),
                same_final=n(same),right_H=n(err&at_H),not_next=n(err&~next_val),graphs=len(np.unique(m['gid'][err]))))
        o=first(bad);b=first((o>0)&(T>o)&right&mask)
        past=np.vstack([Y[0],a[:-1]])
        refchanged=Y[:-1]!=y
        nochange=past==a
        for lab,g in [('before',o<end),('at',o==end),('after',o>end)]:
            k=valid&(o>0)&g;h=k&(b>0)
            trace.append(dict(**q,first_vs_finalized=lab,errors=n(k),first_back=n(h),back_same_truth=n(h&~at(refchanged,b)),
                only_truth_changed=n(h&at(nochange,b)),both_changed=n(h&at(refchanged,b)&~at(nochange,b)),end_right=n(k&at_H)))
        nontrivial=bad&~((T<H)&(a==np.vstack([y[1:],y[-1]])))
        times.append(dict(**q,n=n(valid),ever=n(o>0),ever_except_next=n(nontrivial.any(0)),
                   first_only_future=n((o>0)&~nontrivial.any(0)),H=n(at_H),reach=n(at_r),fixed=n(at_e)))
        counts=[np.bincount(gs,weights=v).astype(int) for v in (valid,at_r,at_e,at_H,(o>0),early[arm])]
        for i,g in enumerate(ids):graph.append(dict(**q,gid=int(g),**dict(zip(['n','reach','fixed','H','ever_wrong','first_next'],[a[i] for a in counts]))))
    for a,b in [('C','D3'),('D2','D3'),('D1','D3')]:
        for title,t in [('reach',reach),('fixed',end)]:
            x=at(m[a],t);z=at(m[b],t);r=at(y,t)
            for opt,w in [('both_ok',(x==r)&(z==r)),('only_a',(x==r)&(z!=r)),('only_b',(x!=r)&(z==r)),('both_wrong_same',(x==z)&(x!=r)),('both_wrong_diff',(x!=z)&(x!=r)&(z!=r))]:
                use=w&valid
                cross.append(dict(**base,a=a,b=b,at=title,group=opt,n=n(use),a_end=n(use&good[a]),b_end=n(use&good[b]),
                    a_fixed=n(use&anchors[a]),b_fixed=n(use&anchors[b])))
save('directions',res);save('return',trace);save('matched',cross);save('ever',times);save('graph',graph);save('reach_back',reach_back)
print('done',len(res),len(trace),len(cross),len(times),len(graph))
