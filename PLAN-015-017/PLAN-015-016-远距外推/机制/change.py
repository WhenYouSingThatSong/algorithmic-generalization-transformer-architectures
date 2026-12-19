"""Replay FR/field-TF concurrently; one splice per copy; neither across weights nor across examples."""
from far import *
import gzip
def path(e,v,t):
    z=[v]
    for time in (t,t-1):
        if time<0 or z[-1]==e.source:break
        pool=[int(u) for u,w in zip(e.neighbors[z[-1]],e.weights[z[-1]]) if w and ref(e,time)[u]>=0 and int(ref(e,time)[u])+int(w)==ref(e,time+1)[z[-1]]]
        if not pool:break
        j=min(pool)
        if j in z or j==e.source:break
        z.append(j)
    return z
def incoming(e,v):
    return [int(u) for u,w in zip(e.neighbors[v],e.weights[v]) if w]
def branch(M,L,T,tf):
    x=collate(L).inputs;layout=M._layout(x);s=M.initial_state(x)
    rec=[(s,s,target(L,0))]
    for t in range(1,T+1):
        z=M._step(x,s,layout)
        s=teacher(M,L,t,z.state[2]) if tf else z.state
        rec.append((s,z.state,hard(z,x)))
    return rec
def cut(state,i,n):return tuple(z[i,:n].clone() for z in state)
def padstack(B,key,n):
    return tuple(torch.stack([torch.nn.functional.pad(b[key][j],(0,0,0,n-len(b[key][j])) if j!=1 else (0,n-len(b[key][j]))) for b in B]) for j in range(3))
def evaluate(M,B,res):
    L=[b['e'] for b in B];x=collate(L).inputs;lay=M._layout(x);n=x.valid.shape[1]
    # Reference activations occur in the update from t to t+1 using teacher truth at t.
    s=padstack(B,'truth',n)
    mods=[mod for l in M.layers for mod in (l.out,l.ff)]
    capture=[];hooks=[mod.register_forward_hook(lambda mod,i,z:capture.append(z)) for mod in mods]
    r=M._step(x,s,lay)
    for h in hooks:h.remove()
    assert len(capture)==4
    for i,b in enumerate(B):
        assert hard(r,x)[i,b['v']].item()==b['rt']
    s=padstack(B,'orig',n)
    hooks=[]
    for j,mod in enumerate(mods):
        rows=[(i,b['v']) for i,b in enumerate(B) if b['mode']=='block'+str(j)]
        if rows:
            def patch(mod,inputs,z,rows=rows,j=j):
                ii,vv=zip(*rows)
                z=z.clone()
                z[list(ii),list(vv)]=capture[j][list(ii),list(vv)]
                return z
            hooks.append(mod.register_forward_hook(patch))
    for i,b in enumerate(B):
        m=b['mode'];j=b['where']
        if m in ('soft','bothsoft','exact','bothexact'):
            src=b['soft'] if 'soft' in m else b['truth']
            for f in (0,1):s[f][i,j]=src[f][j]
        if m in ('h','bothsoft','bothexact'):s[2][i,j]=b['truth'][2][j]
        if m=='old':s[2][i,j]=b['prev'][j]
        if m=='zero':s[2][i,j].zero_()
    for d in range(1,4):
        z=M._step(x,s,lay);s=z.state
        if d==1:
            for h in hooks:h.remove()
        act=hard(z,x).numpy()
        prob=z.distance_logits.softmax(-1).numpy();rp=z.state[1].numpy()
        for i,b in enumerate(B):
            e=b['e'];v=b['v'];t=b['t'];child=b['child'];post=act[i,:len(e.neighbors)]
            y=ref(e,t+d);base=b['future'][d-1];bad=post[child]!=y[child];prevbad=base[child]!=y[child]
            if b['mode']=='orig':
                assert np.array_equal(post,base),(b['sid'],d,np.where(post!=base))
            a=int(y[v]);assert a>=0
            res.append(dict(sid=b['sid'],pos=b['pos'],where=b['where'],mode=b['mode'],d=d,y=a,
                fr=int(base[v]),pred=int(post[v]),p=round(float(prob[i,v,a]*rp[i,v]),8),reach=round(float(rp[i,v]),8),
                edges=len(child),bad=int(bad.sum()),new=int((bad&~prevbad).sum()),fixed=int((~bad&prevbad).sum())))
def step(M,k,G,a,sd,sm):
    f=here/'sel01/sites.csv'
    with f.open() as h:
        rows=[r for r in csv.DictReader(h) if r['task']==k and int(r['seed'])==sd and r['owner'] in (a,'all')+ (('pair',) if a in ('D1','D3') else ())]
    if sm:
        rows=[r for group in sorted({r['group'] for r in rows}) for r in [next(x for x in rows if x['group']==group)]]
    todo=defaultdict(list)
    for r in rows:todo[int(r['g'])].append(r)
    L=sorted([e for e in G if e.seed in todo],key=lambda e:len(e.neighbors))
    hist=history(k,a,sd,L)
    lines=[];records=[];res=[];B=[]
    for j in range(0,len(L),12):
        E=L[j:j+12];T=max(int(r['t']) for e in E for r in todo[e.seed])+3
        fr=branch(M,E,T,False);tf=branch(M,E,T,True)
        for i,e in enumerate(E):
            n=len(e.neighbors);g=e.seed
            for r in todo[g]:
                sid=int(r['sid']);t=int(r['t']);v=int(r['v'])
                parents=incoming(e,v)
                child=[j for j in range(n) if j!=e.source and v in incoming(e,j)]
                chain=path(e,v,t)[:2]
                orig=cut(fr[t][0],i,n);truth=cut(tf[t][0],i,n);soft=cut(tf[t][1],i,n)
                prev=fr[t-1][0][2][i,:n].clone()
                assert torch.equal(soft[2],truth[2])
                future=[fr[t+d][2][i,:n].numpy().copy() for d in range(1,4)]
                for tt in range(max(0,min(t-1,int(r['initial']))),t+4):
                    y=ref(e,tt);p=fr[tt][2][i,:n].numpy();q=tf[tt][2][i,:n].numpy()
                    for u in sorted(set(chain+parents)):
                        lines.append(dict(sid=sid,t=tt,u=u,role='target' if u==v else 'parent' if u in parents else 'ancestor',
                         truth=y[u],hr=hist[g][tt,u],fr=p[u],tf=q[u],bad=int(p[u]!=hist[g][tt,u])))
                for pos,u in enumerate(chain):
                    target0=int(ref(e,t)[u]);prior=fr[t][2][i,:n].numpy()
                    records.append(dict(sid=sid,pos=pos,where=u,fr=prior[u],tf=int(tf[t][2][i,u]),truth=target0,
                      v0=prior[v],y0=ref(e,t)[v],y1=ref(e,t+1)[v],fr1=future[0][v],tf1=int(tf[t+1][2][i,v]),
                      upstream_ok=int(np.array_equal(prior[parents],ref(e,t)[parents])),parents=len(parents),
                      maxsoft=float((orig[0][u]-soft[0][u]).abs().max()),maxexact=float((orig[0][u]-truth[0][u]).abs().max()),
                      dh=float((orig[2][u]-truth[2][u]).norm()),dr=float(abs(orig[1][u]-soft[1][u])),
                      dprev=float((prev[u]-orig[2][u]).norm()),orig_ok=int(np.array_equal(prior,hist[g][t]) and np.array_equal(future[0],hist[g][t+1]))))
                    modes=['soft','h','bothsoft','exact','bothexact']
                    if pos==0:modes+=['orig']
                    if r['section']!='s2':modes+=['old']
                    if r['section']=='s3' and pos==0:modes+=['block'+str(d) for d in range(4)]
                    if r['section']=='s4':modes+=['zero']
                    for mode in modes:
                        B.append(dict(sid=sid,e=e,t=t,v=v,pos=pos,where=u,mode=mode,orig=orig,truth=truth,soft=soft,prev=prev,
                                      future=future,child=child,rt=int(tf[t+1][2][i,v])))
                        if len(B)>=36:evaluate(M,B,res);B=[]
        del fr,tf
    if B:evaluate(M,B,res)
    for name,A in [('changes',res),('history',lines),('before',records)]:
        if not A:continue
        with gzip.open(out/(k+'-'+name+'.csv.gz'),'xt',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(A[0]));w.writeheader();w.writerows(A)
    assert len({r['sid'] for r in records})==len(rows)
    print(k,len(rows),len(records),len(res),flush=True)
if __name__=='__main__':
    a=sys.argv[2];sd=int(sys.argv[3]);M=load(a,sd)
    for k in focal:
        if a not in focus(k):continue
        step(M,k,graphs_far(k),a,sd,False)
    print('finished',a,sd,flush=True)
